"""
Deep-dive into the gaps found in reverse_engineer.py.

Key gaps:
  1. Fit score: we get 88.5, actual is 63.3 — something penalises heavily
  2. level_fit: we get 0.372, actual is 0.562 — club_elo likely isn't team_elo
  3. style: we get 0.866, actual is 0.987 — wrong similarity or normalisation
  4. EAR–Elo slope: data gives -0.87, site says 36.67 — EAR is cumulative, Δelo is per-match

Hypotheses to test:
  A. Fit score uses the MINIMUM component, not average (penalizes weak links)
  B. level_fit uses squad AVERAGE elo (from squad endpoint), not team_elo
  C. style uses player z-scores normalised differently (percentile-based?)
  D. EAR per match ≠ EAR180; the ~36 slope is over the 180-day window
"""
import json, math, statistics
from pathlib import Path

data       = json.loads(Path("playerelo_data/reverse_eng_data.json").read_text())
history    = data["history"]
fit_rm     = data["fit_current_club"]
style_p    = data["style_player"]
style_c    = data["style_club"]

fit        = fit_rm["fit"]
overall    = fit["overall"]
families   = fit["families"]

# ─── Component values ─────────────────────────────────────────────────────
components = {}
for fam in families.values():
    for c in fam:
        if c["value"] is not None:
            components[c["key"]] = c["value"]

vals  = list(components.values())
score = overall["score"]

print("=" * 60)
print("1. FIT SCORE FORMULA SEARCH")
print("=" * 60)
print(f"Components: {components}")
print(f"Target: {score}")

# Hypothesis A: geometric mean
gm = math.prod(vals) ** (1/len(vals)) * 100
print(f"\nGeometric mean ×100         : {gm:.2f}")

# Hypothesis B: harmonic mean
hm = len(vals) / sum(1/v for v in vals if v) * 100
print(f"Harmonic mean ×100           : {hm:.2f}")

# Hypothesis C: minimum component × 100
mn = min(vals) * 100
print(f"Minimum ×100                 : {mn:.2f}")

# Hypothesis D: product of all components × 100 (multiplicative)
pr = math.prod(vals) * 100
print(f"Product ×100                 : {pr:.6f}")

# Hypothesis E: square root of product × 100
spr = math.sqrt(math.prod(vals)) * 100
print(f"sqrt(product) ×100           : {spr:.2f}")

# Hypothesis F: weighted geometric mean per family then geo of families
t_vals = [c["value"] for c in families["tactical"]   if c["value"] is not None]
f_vals = [c["value"] for c in families["financial"]  if c["value"] is not None]
s_vals = [c["value"] for c in families["strategic"]  if c["value"] is not None]

t_gm = math.prod(t_vals) ** (1/len(t_vals))
f_gm = math.prod(f_vals) ** (1/len(f_vals))
s_gm = math.prod(s_vals) ** (1/len(s_vals))
family_gm = (t_gm * f_gm * s_gm) ** (1/3) * 100
print(f"Geo-mean of family geo-means : {family_gm:.2f}")

# Hypothesis G: arithmetic of families via harmonic of each
t_hm = len(t_vals) / sum(1/v for v in t_vals) if all(t_vals) else 0
s_hm = len(s_vals) / sum(1/v for v in s_vals) if all(s_vals) else 0
f_hm = f_vals[0] if f_vals else 0
family_harm_avg = (t_hm + f_hm + s_hm) / 3 * 100
print(f"Avg of family harmonic means : {family_harm_avg:.2f}")

# Hypothesis H: score = family_geo_mean (not average)
print(f"\nt_gm={t_gm:.4f}, f_gm={f_gm:.4f}, s_gm={s_gm:.4f}")
print(f"Avg of family gm: {(t_gm+f_gm+s_gm)/3*100:.2f}")

# Hypothesis I: score = product of family averages
t_am = sum(t_vals)/len(t_vals)
f_am = sum(f_vals)/len(f_vals)
s_am = sum(s_vals)/len(s_vals)
prod_fam_avg = t_am * f_am * s_am * 100
print(f"\nProduct of family avgs ×100  : {prod_fam_avg:.2f}")
prod_fam_gm  = t_gm * f_gm * s_gm * 100
print(f"Product of family gms ×100   : {prod_fam_gm:.2f}")

# Hypothesis J: strategic family has WEIGHTS (not equal)
# playing_time=0.5 is a major drag — maybe it carries more weight
# Brute-force: try all 4-weight combos for strategic family
s_keys   = ["corridor", "level_fit", "playing_time", "success_fit"]
s_scores = [components[k] for k in s_keys]
print(f"\nStrategic components: {dict(zip(s_keys, s_scores))}")

# If playing_time has weight 2x:
for w_pt in [1, 1.5, 2, 2.5, 3]:
    # equal weights for others
    weights = [1, 1, w_pt, 1]
    wsum = sum(weights)
    s_w = sum(v*w for v,w in zip(s_scores, weights)) / wsum
    total = (t_am + f_am + s_w) / 3 * 100
    print(f"  playing_time weight={w_pt}: strategic={s_w:.4f}, total={total:.1f}")

# Hypothesis K: the 63.3 could come from a single-axis penalty.
# "a step down" (level_fit=0.56) and "likely to start" (playing_time=0.5)
# together drag the score if strategic counts more
for ws, wt, wf in [(0.5,0.35,0.15),(0.6,0.3,0.1),(0.55,0.35,0.1),(0.65,0.25,0.1)]:
    v = (wt*t_am + wf*f_am + ws*s_am) * 100
    print(f"  strategic_w={ws}, tactical_w={wt}, financial_w={wf}: score={v:.1f}")


print("\n\n" + "=" * 60)
print("2. LEVEL_FIT FORMULA — squad elo hypothesis")
print("=" * 60)
# The API returned team_elo=2532, player_elo=2623.
# But the club endpoint also has avg_value_top11 and median_value.
# Maybe level_fit uses the squad's AVERAGE elo (from /v1/clubs/{id}/players)
# rather than team_elo.  We don't have that — but we can work backwards.
#
# Given level_fit = 0.5617 and player_elo=2623, what club_elo would fit
# the standard Elo formula exactly?

target_lf = 0.5617471723671096
player_elo = 2623

# sigmoid(−diff/400) = target → −diff/400 = log10(1/target − 1)
# diff = player − club → club = player − diff
ratio = (1 / target_lf) - 1
log_ratio = math.log10(ratio)
implied_diff = 400 * log_ratio     # = (player - club) / 400 * 400
implied_club = player_elo - implied_diff
print(f"\nIf level_fit = 1/(1+10^(diff/400)):")
print(f"  log10(1/target - 1) = {log_ratio:.6f}")
print(f"  implied (player_elo - club_elo) = {implied_diff:.2f}")
print(f"  implied club_elo = {implied_club:.2f}")
print(f"  actual team_elo from API = 2532  (diff would need to be {player_elo-implied_club:.2f})")

# What if they use (player_elo - avg_squad_elo) / custom_scale?
for scale in [200, 300, 400, 500]:
    for club_elo_try in [2400, 2450, 2480, 2500, 2520, 2532, 2550]:
        diff = player_elo - club_elo_try
        v = 1 / (1 + 10**(diff/scale))
        if abs(v - target_lf) < 0.01:
            print(f"  scale={scale}, club_elo={club_elo_try}: level_fit={v:.6f} (target {target_lf:.4f})")

# Gaussian / linear models
for scale in [100, 150, 200, 250, 300]:
    # gaussian: exp(-(diff/scale)^2)
    for diff_try in range(-200, 200, 5):
        v = math.exp(-(diff_try/scale)**2)
        if abs(v - target_lf) < 0.005:
            implied_c = player_elo - diff_try
            print(f"  Gaussian scale={scale}: diff={diff_try}, club_elo≈{implied_c}, level_fit={v:.4f}")


print("\n\n" + "=" * 60)
print("3. STYLE SIMILARITY — deeper analysis")
print("=" * 60)

# The player radar z-scores and club axes are on the same 6 axes.
# Target = 0.9869.  Our cosine = 0.866.
# Hypothesis: they use a positional subset of axes (e.g. only attacking axes for strikers)
axes_labels = style_p["radar"]["stats"]
player_z    = style_p["radar"]["z"]
club_axes   = style_c["axes"]

# Attacker-relevant axes might be: Attacking, Dribbling, Chance Creation
attacker_axes = ["Attacking", "Dribbling", "Chance Creation"]
idx_att = [axes_labels.index(a) for a in attacker_axes]
pz_att  = [player_z[i] for i in idx_att]
cv_att  = [club_axes[a] for a in attacker_axes]

def cos(a, b):
    d = sum(x*y for x,y in zip(a,b))
    return d / (math.sqrt(sum(x*x for x in a)) * math.sqrt(sum(y*y for y in b)))

print(f"\nCosine (attacker subset only) : {cos(pz_att, cv_att):.6f}")
print(f"(1 + cos_att) / 2            : {(1+cos(pz_att,cv_att))/2:.6f}")

# Hypothesis: normalise player z to [0,1] percentile, then cosine
# The player profile already has percentile ranks: "pct" field in style cards
cards = {c["k"]: (c["v"], c["pct"]/100) for c in style_p["cards"]}
print(f"\nPlayer style cards with percentiles: {cards}")

# What if style = cosine between percentile vectors and some club representation?
# Club doesn't have percentiles, so maybe both are normalised to [0,1] via min-max

# Try: map player z to [0,1] and club axes to [0,1] within their own ranges
# We only have one player and one club, so we can't compute min-max.
# But the z-scores + percentiles suggest: style = some distance on the percentile space

# Another hypothesis: the "style" value IS the cosine BUT computed differently.
# Let's try: use percentile values for player and re-derive club matching.
# If player pct = [0.98, 0.86, 0.98, 0.97, ?, 0.82] vs club axes normalised...
# We need to know club's percentile ranks, which we'd need a full dataset for.

# Best available: test (1+pearson)/2 and shifted cosine variants
print("\nAdditional similarity metrics:")
all_z  = player_z
all_c  = [club_axes[ax] for ax in axes_labels]
pearson_r = (sum((a - sum(all_z)/len(all_z)) * (b - sum(all_c)/len(all_c))
              for a,b in zip(all_z, all_c))
             / (math.sqrt(sum((a-sum(all_z)/len(all_z))**2 for a in all_z))
                * math.sqrt(sum((b-sum(all_c)/len(all_c))**2 for b in all_c))))
print(f"  (1+pearson)/2              : {(1+pearson_r)/2:.6f}")

# Weighted cosine: axes may have different importance for attacker
weights_att = {"Possession":0.5, "Chance Creation":1.0, "Attacking":2.0,
               "Dribbling":1.5, "Pressing & Duels":0.5, "Discipline":0.5}
wz = [player_z[i] * weights_att[axes_labels[i]] for i in range(6)]
wc = [all_c[i] * weights_att[axes_labels[i]] for i in range(6)]
cos_weighted = cos(wz, wc)
print(f"  Cosine (attacker weights)  : {cos_weighted:.6f}")
print(f"  (1+cos_weighted)/2         : {(1+cos_weighted)/2:.6f}")

# What value do we need to get 0.9869?
target_style = 0.9868600265780857
print(f"\nTarget: {target_style}")
print(f"None of our metrics hit it exactly → likely uses pct-normalised vectors")
print(f"or a custom sigmoid/scaling on top of cosine.")


print("\n\n" + "=" * 60)
print("4. EAR vs Δelo — cumulative vs per-match distinction")
print("=" * 60)

# The site says EAR180 adds 36.67 Elo pts per EAR unit.
# EAR_180 is the SUM of per-match EAR over last 180 days.
# Elo_180 change = player_elo_now - player_elo_180_days_ago
# So: Δelo_180 ≈ 36.67 × EAR_180

# Get Mbappe's EAR_180 = 8.97 (from profile)
# Elo 180 days ago: find it in history
from datetime import datetime, timedelta
today_str  = history[-1]["date"]
today_dt   = datetime.strptime(today_str, "%Y-%m-%d")
cutoff_dt  = today_dt - timedelta(days=180)
cutoff_str = cutoff_dt.strftime("%Y-%m-%d")

# Find the last elo before/at the cutoff
elo_180_ago = None
for h in history:
    if h["date"] <= cutoff_str:
        elo_180_ago = h["elo"]
    else:
        break

elo_now     = history[-1]["elo"]
ear_180     = 8.97   # from player profile

if elo_180_ago:
    delta_180 = elo_now - elo_180_ago
    implied_slope = delta_180 / ear_180 if ear_180 else None
    print(f"\nElo now            : {elo_now}")
    print(f"Elo 180 days ago   : {elo_180_ago}  (cutoff {cutoff_str})")
    print(f"Δelo over 180 days : {delta_180:+.2f}")
    print(f"EAR_180            : {ear_180}")
    print(f"Implied slope      : {implied_slope:.2f} Elo pts per EAR unit")
    print(f"Site claims        : 36.67 Elo pts per EAR unit")
    print(f"Ratio              : {implied_slope/36.67:.3f}")
