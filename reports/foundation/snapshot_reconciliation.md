# Đối chiếu snapshot hiện có

Thực hiện 12/12/2026 bằng kiểm kê chỉ đọc. Danh sách từng file derived, SHA-256, kích thước, thời gian sửa và số dòng CSV/JSONL nằm trong `artifact_inventory.csv`. Các thư mục raw được đếm theo collection; hash từng payload sẽ được ghi trong offline importer của mục 1.2.

| Nhánh | Dữ liệu quan sát trong workspace | Diễn giải cho triển khai |
|---|---|---|
| Players_database | `processed/player_season.csv`: 14.012 player-seasons; 4.310 players theo `preprocess_report.json`. | Dataset EDA cũ. Coverage không đồng đều theo CLB/mùa; không dùng trực tiếp làm roster chuẩn tại một ngày bất kỳ. |
| FotMob player database mới | 6.137 file `FotMob_Big5_2021_2027/players/*.json`, 2.051 file league stat. | Có nguyên liệu cho importer; chưa có canonical processed layer tương ứng. |
| Corpus player cũ | 4.338 file JSON trong `New folder/players_json`, gồm `run_report.json`; proposal ghi 4.337 player payload. | Lưu là một legacy snapshot riêng, không coi tên file là ID canonical. |
| FotMob matches | 1.154 file raw match `.json.gz`, 8.913 fixture rows; bản `processed/matches.csv` và `audits/completeness.json` chỉ có 20 match rows. | Bản build ở `2026-11-10T09:25:53Z`. 1.134 raw match files có mtime sau thời điểm build, giải thích chênh lệch; cần rebuild có manifest cố định ở pha 1–2 trước khi dùng processed match tables. Manifest cũ có 189 dòng, không bao phủ đầy đủ các file raw vì match sampler dùng luồng thu thập riêng. |
| PlayerElo current snapshot | `big5_transfer_fit_train.csv`: 7.714 rows; `big5_weak_starter_train.csv`: 576 rows. `training_audit.json` ghi 96 clubs, 35 weak-starter positives và 0 explicit gap positives. | Các nhãn này là snapshot API tháng 11/2026, không phải kết quả chuyển nhượng lịch sử. |
| PlayerElo historical positions | `derived/positions*` và các model runs tồn tại. | Nhãn deployment/weak rating dựa trên mẫu trận, khác mục tiêu ≥900 phút mùa đầu trong proposal. Chưa đưa model vào sản phẩm tuyển dụng. |
| P0 trong thiết kế ngày 05/11 | Không tìm thấy `merged/players_p0.csv`, `teams_p0.csv`, `transfers_p0.csv` và các bảng P0 liên quan trong workspace. | Những con số P0 trong tài liệu cũ là tham chiếu lịch sử, chưa được kiểm chứng bằng artifact tại đây. |

## Giới hạn của bản kiểm kê

- `artifact_inventory.csv` hash từng file derived và index nhỏ. Nó ghi thư mục raw theo số file và byte; pha 1.2 sẽ hash và version từng payload.
- `producer` của một số model runs chỉ xác định được nhóm `train_*.py` vì run metadata chưa ghi rõ command/script cụ thể. Điều này được giữ là unresolved provenance để xử lý trong mục 5.4.
- Mtime chỉ hỗ trợ giải thích thứ tự build/thu thập, không chứng minh khi nào thông tin từ provider được công bố.
- Số dòng CSV là số record trong file tại ngày kiểm kê; nó không tự chứng minh chất lượng hoặc độ phủ của entity.

## Quyết định cho MVP

Chọn Arsenal (FotMob team ID 9825), Premier League, quyết định ngày 01/07/2025 làm pilot kỹ thuật. Bảng `Players_database/eda/tables/01b_coverage_by_team_season.csv` ghi 100% phút Arsenal mùa 2024/25 trong dataset cũ; đây là tín hiệu tốt cho prior player statistics. Historical membership, manager tenure, current squad và transfer events tại cutoff vẫn cần qua source/identity gates trước khi phát hành chẩn đoán. Ví dụ tactical brief là giả định của analyst, không gán cho chiến thuật quan sát được của HLV.
