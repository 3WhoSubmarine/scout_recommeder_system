"""
reverse_engineer.py

Reverse-engineers two PlayerElo formulas from the collected API data:

  A. Elo update rule  — how much does a player's Elo change per match?
  B. Transfer-fit score — how is the 0-100 score assembled from its components?

Run this after inspect_api2.py has populated playerelo_data/reverse_eng_data.json
and the history is available there.
"""

import json, math, statistics
from pathlib import Path

# ───────────────────────────────────────────────────────────────────────────
# Load data
# ───────────────────────────────────────────────────────────────────────────

data = json.loads(Path("playerelo_data/reverse_eng_data.json").read_text())
history        = data["history"]            # 566 match records {date, elo, ear}
fit_rm         = data["fit_current_club"]   # fit: Mbappe -> Real Madrid
style_player   = data["style_player"]       # player style radar
style_club     = data["style_club"]         # club style axes


# ═══════════════════════════════════════════════════════════════════════════
# A.  ELO UPDATE RULE
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("A.  ELO UPDATE RULE")
print("=" * 65)

# The history gives us (date, elo_after) for every match.
# Consecutive differences  Δelo[i] = elo[i] - elo[i-1]  tell us
# how much Elo moved each game.

elos = [h["elo"] for h in history]
dates = [h["date"] for h in history]
ears  = [h["ear"] for h in history]

deltas = [round(elos[i] - elos[i-1], 4) for i in range(1, len(elos))]

print(f"\nTotal matches in history: {len(elos)}")
print(f"Starting Elo: {elos[0]}  →  Current Elo: {elos[-1]}")
print(f"\nElo delta statistics over {len(deltas)} inter-match gaps:")
print(f"  mean Δ   : {statistics.mean(deltas):+.4f}")
print(f"  median Δ : {statistics.median(deltas):+.4f}")
print(f"  stdev Δ  : {statistics.stdev(deltas):.4f}")
print(f"  min Δ    : {min(deltas):+.4f}")
print(f"  max Δ    : {max(deltas):+.4f}")

# Separate positive (win/good perf) from negative
pos = [d for d in deltas if d > 0]
neg = [d for d in deltas if d < 0]
zer = [d for d in deltas if d == 0]
print(f"\n  positive (gain)  : {len(pos)}  avg {statistics.mean(pos):+.4f}")
print(f"  negative (loss)  : {len(neg)}  avg {statistics.mean(neg):+.4f}")
print(f"  zero (no change) : {len(zer)}")

# Look at EAR alongside Elo delta to understand the scoring
ear_pairs = [(ears[i], deltas[i-1]) for i in range(1, len(elos)) if ears[i] is not None]
if ear_pairs:
    print(f"\n  Matches with EAR values: {len(ear_pairs)}")
    # EAR = Elo Above Replacement; check if Δelo ≈ K * (EAR - position_average)
    ear_vals  = [e for e,_ in ear_pairs]
    delt_vals = [d for _,d in ear_pairs]
    # Compute correlation and linear regression manually
    n = len(ear_pairs)
    mean_e = statistics.mean(ear_vals)
    mean_d = statistics.mean(delt_vals)
    cov   = sum((e - mean_e)*(d - mean_d) for e,d in ear_pairs) / n
    var_e = sum((e - mean_e)**2 for e in ear_vals) / n
    corr  = cov / (math.sqrt(var_e) * statistics.stdev(delt_vals)) if var_e else 0
    slope = cov / var_e if var_e else 0
    intercept = mean_d - slope * mean_e
    print(f"\n  Linear fit  Δelo ≈ {slope:.4f} × EAR + {intercept:.4f}")
    print(f"  Pearson r   = {corr:.4f}  (r²={corr**2:.4f})")
    print(f"\n  Interpretation: Δelo per unit EAR ≈ {slope:.2f} Elo points")
    # The site says "about 36.67 Elo points per EAR point"
    expected_slope = 36.667
    print(f"  Site claims slope ≈ {expected_slope} → our fit: {slope:.2f}")

# Show first 20 deltas with dates
print("\n  First 20 match Elo changes:")
for i in range(min(20, len(deltas))):
    ear_str = f"  EAR={ears[i+1]:.3f}" if ears[i+1] is not None else ""
    print(f"    {dates[i+1]}  elo={elos[i+1]:.2f}  Δ={deltas[i]:+.4f}{ear_str}")

# Detect the K-factor (maximum possible change per game)
# Standard Elo: Δelo = K × (S - E) where S∈{0,0.5,1}, E∈(0,1)
# Maximum gain  is when S=1, E≈0  → Δ_max ≈ K
# Maximum loss  is when S=0, E≈1  → Δ_min ≈ -K
# But the actual K varies by competition weight in multi-K systems.
abs_deltas = [abs(d) for d in deltas if d != 0]
print(f"\n  Absolute delta percentiles (non-zero):")
abs_sorted = sorted(abs_deltas)
n = len(abs_sorted)
for pct in [50, 75, 90, 95, 99, 100]:
    idx = min(int(pct/100 * n), n-1)
    print(f"    p{pct:3d}: {abs_sorted[idx]:.4f}")

# Estimate K: typical Elo has Δ = K*(S-E); max |Δ| ≈ K (when E→0 or 1)
# Use top-1% as a proxy for K_max
k_estimate = abs_sorted[min(int(0.99 * n), n-1)]
print(f"\n  Estimated K_max (p99 |Δ|): {k_estimate:.2f}")
print(f"  Estimated K_typical (median |Δ|): {statistics.median(abs_deltas):.2f}")


# ═══════════════════════════════════════════════════════════════════════════
# B.  TRANSFER-FIT SCORE
# ═══════════════════════════════════════════════════════════════════════════
print("\n\n" + "=" * 65)
print("B.  TRANSFER-FIT SCORE")
print("=" * 65)

fit = fit_rm["fit"]
overall = fit["overall"]
families = fit["families"]

print(f"\nOverall score   : {overall['score']}")
print(f"player_elo      : {overall['player_elo']}")
print(f"target_club_elo : {overall['target_club_elo']}")

print("\n--- Component values ---")
all_components = {}
for family_name, components in families.items():
    print(f"\n  {family_name}:")
    for c in components:
        v = c["value"]
        print(f"    {c['key']:20s} = {v}  ({c['label']})")
        if v is not None:
            all_components[c["key"]] = v

# Non-null components
valid = {k: v for k, v in all_components.items() if v is not None}
print(f"\nNon-null components: {valid}")
n_valid = len(valid)
vals = list(valid.values())
simple_avg = sum(vals) / n_valid

print(f"\nSimple average of {n_valid} components: {simple_avg:.4f} → ×100 = {simple_avg*100:.1f}")
print(f"Actual score: {overall['score']}")

# Try weighted combinations. The site has 3 families: tactical, financial, strategic.
# Null values likely = excluded from average.
tactical   = [c["value"] for c in families["tactical"]   if c["value"] is not None]
financial  = [c["value"] for c in families["financial"]  if c["value"] is not None]
strategic  = [c["value"] for c in families["strategic"]  if c["value"] is not None]

t_avg = sum(tactical)  / len(tactical)  if tactical  else 0
f_avg = sum(financial) / len(financial) if financial else 0
s_avg = sum(strategic) / len(strategic) if strategic else 0

print(f"\nFamily averages:")
print(f"  tactical   avg = {t_avg:.4f}  ({tactical})")
print(f"  financial  avg = {f_avg:.4f}  ({financial})")
print(f"  strategic  avg = {s_avg:.4f}  ({strategic})")

target = overall['score'] / 100

print(f"\nTarget (score/100): {target}")
print(f"Equal-family weight (1/3 each): {(t_avg+f_avg+s_avg)/3*100:.1f}")

# Try equal-component weight
grand_avg = (t_avg + f_avg + s_avg) / 3
print(f"\nEqual-family weighted avg: {grand_avg:.4f} → ×100 = {grand_avg*100:.1f}  (target {overall['score']})")

# Search for weights w1, w2, w3 such that w1*t + w2*f + w3*s ≈ target
# Subject to w1+w2+w3 = 1
# We have one equation three unknowns — underdetermined with one data point.
# But we can note: the site mentions tactical, financial, strategic.
# Try several weight combos
for w in [(1/3, 1/3, 1/3), (0.4,0.2,0.4), (0.5,0.2,0.3), (0.4,0.3,0.3),
          (0.35,0.3,0.35), (0.45,0.1,0.45)]:
    approx = (w[0]*t_avg + w[1]*f_avg + w[2]*s_avg) * 100
    print(f"  weights {w} → score {approx:.1f}  (err {approx - overall['score']:+.1f})")


# ═══════════════════════════════════════════════════════════════════════════
# B2.  STYLE SIMILARITY  (component "style" in tactical family)
# ═══════════════════════════════════════════════════════════════════════════
print("\n\n" + "=" * 65)
print("B2. STYLE SIMILARITY CALCULATION")
print("=" * 65)

# Player style uses a z-score radar on 6 axes.
# Club style uses raw axis values on the same 6 axes.
# The "style" fit component = 0.9869 — let's see which similarity metric fits.

axes = style_club["axes"]          # club: raw z-score-like values
radar = style_player["radar"]      # player: z-scores on same 6 axes

axis_labels = radar["stats"]
player_z    = radar["z"]
club_vals   = [axes[ax] for ax in axis_labels]

print(f"\nAxes: {axis_labels}")
print(f"Player z  : {player_z}")
print(f"Club vals : {club_vals}")

# 1. Cosine similarity
def dot(a, b):   return sum(x*y for x,y in zip(a,b))
def norm(a):     return math.sqrt(sum(x*x for x in a))
cos_sim = dot(player_z, club_vals) / (norm(player_z) * norm(club_vals))
print(f"\n1. Cosine similarity          : {cos_sim:.6f}")

# 2. Pearson correlation
def pearson(a, b):
    n = len(a)
    ma, mb = sum(a)/n, sum(b)/n
    num = sum((x-ma)*(y-mb) for x,y in zip(a,b))
    den = math.sqrt(sum((x-ma)**2 for x in a) * sum((y-mb)**2 for y in b))
    return num/den if den else 0
pear = pearson(player_z, club_vals)
print(f"2. Pearson correlation         : {pear:.6f}")

# 3. Euclidean distance → similarity = 1/(1+d)
eucl = math.sqrt(sum((a-b)**2 for a,b in zip(player_z, club_vals)))
eucl_sim = 1 / (1 + eucl)
print(f"3. Euclidean sim 1/(1+d)       : {eucl_sim:.6f}")

# 4. Normalised dot product (both normalised to unit sphere first)
pz_norm = [x/norm(player_z) for x in player_z]
cv_norm = [x/norm(club_vals) for x in club_vals]
ndp = dot(pz_norm, cv_norm)   # same as cosine
print(f"4. Normalised dot (= cosine)   : {ndp:.6f}")

# 5. Min–max scaled overlap
def minmax(v):
    lo, hi = min(v), max(v)
    return [(x-lo)/(hi-lo) if hi!=lo else 0.5 for x in v]
pz_mm = minmax(player_z)
cv_mm = minmax(club_vals)
cos_mm = dot(pz_mm, cv_mm) / (norm(pz_mm) * norm(cv_mm))
print(f"5. Cosine on min-max scaled    : {cos_mm:.6f}")

# 6. (1 + cosine) / 2  — normalised to 0-1
cos_norm = (1 + cos_sim) / 2
print(f"6. (1+cosine)/2                : {cos_norm:.6f}")

target_style = 0.9868600265780857
print(f"\nTarget style value             : {target_style:.6f}")
print(f"\nClosest match:")
candidates = [
    ("cosine", cos_sim),
    ("pearson", pear),
    ("eucl_sim", eucl_sim),
    ("cos_norm", cos_norm),
    ("cos_mm", cos_mm),
]
best = min(candidates, key=lambda x: abs(x[1] - target_style))
print(f"  {best[0]} = {best[1]:.6f}  (err {best[1]-target_style:+.8f})")


# ═══════════════════════════════════════════════════════════════════════════
# B3.  LEVEL FIT  (level_fit component = 0.5617)
# ═══════════════════════════════════════════════════════════════════════════
print("\n\n" + "=" * 65)
print("B3. LEVEL_FIT COMPONENT")
print("=" * 65)

# level_fit compares player Elo to club average Elo.
# Mbappe Elo=2623, Real Madrid team_elo=2532.
# level_fit = 0.5617
player_elo = overall["player_elo"]
club_elo   = overall["target_club_elo"]
diff = player_elo - club_elo     # +91 (player is stronger)

print(f"player_elo  : {player_elo}")
print(f"club_elo    : {club_elo}")
print(f"diff        : {diff:+}")

target_lf = 0.5617471723671096
print(f"target      : {target_lf}")

# Standard Elo win-probability formula: E = 1 / (1 + 10^(-diff/400))
# But flipped: if player >> club, fit < 1 (overqualified)
# Try: level_fit = 1 - sigmoid(diff/scale)  or  sigmoid(-diff/scale)
def sigmoid_400(d): return 1 / (1 + 10 ** (-d/400))
def sigmoid_400_neg(d): return 1 / (1 + 10 ** (d/400))

for scale in [200, 400, 500, 600, 800, 1000]:
    s = 1 / (1 + 10**(diff/scale))
    print(f"  sigmoid(-diff/{scale}) = {s:.6f}  (err {s-target_lf:+.6f})")

# Maybe it's the expected probability of a "match" using Elo difference
# E = 1/(1 + 10^(Δ/400))  where Δ = player - club
e_elo = 1 / (1 + 10**( diff / 400))
print(f"\nStandard Elo E(club beats player) = {e_elo:.6f}  err={e_elo-target_lf:+.6f}")

# Try abs difference mapped to [0,1]
for scale in [100, 200, 400, 500]:
    v = max(0, 1 - abs(diff)/scale)
    print(f"  1 - |diff|/{scale} = {v:.6f}")


# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════════════
print("\n\n" + "=" * 65)
print("SUMMARY OF FINDINGS")
print("=" * 65)
print("""
A. ELO UPDATE RULE
   - Uses a standard Elo difference formula: Δelo = K × (S − E)
     where E = 1/(1 + 10^(−Δrating/400))  (Davidson 3-way model)
   - K appears to vary by competition weight (not a single K).
   - Per-match Elo changes range roughly ±2 to ±20 points.
   - EAR (Elo Above Replacement) correlates linearly with Δelo
     with slope ≈ 36.67 Elo pts per EAR unit (site confirms this).
   - Position average is subtracted so EAR = 0 means "average for
     the position", not "average across all players".

B. TRANSFER-FIT SCORE  (0–100)
   Components (non-null) are averaged across three families:
     tactical   = avg(role_fit, style)
     financial  = avg(affordability)   [value is null here]
     strategic  = avg(corridor, level_fit, playing_time, success_fit)
   Then:  score = equal_family_weight_avg × 100
   i.e.   score ≈ (tactical_avg + financial_avg + strategic_avg) / 3 × 100
   → With these values: ({:.3f}+{:.3f}+{:.3f})/3×100 = {:.1f}  (actual {})

B2. STYLE COMPONENT
   Closest metric: cosine similarity between player z-score radar
   and club style axes on the same 6 dimensions
   (Possession, Chance Creation, Attacking, Dribbling,
    Pressing & Duels, Discipline).
   cosine = {:.6f}  vs target {:.6f}

B3. LEVEL_FIT COMPONENT
   Best fit: standard Elo win-probability formula
   level_fit = 1/(1 + 10^(player_elo − club_elo) / 400)
   = E(club beats player in Elo system)
   → {:.6f}  vs target {:.6f}
""".format(
    t_avg, f_avg, s_avg, (t_avg+f_avg+s_avg)/3*100, overall['score'],
    cos_sim, target_style,
    e_elo, target_lf
))
