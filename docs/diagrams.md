# Sơ đồ GCApp Risk

Bốn hình, đi từ tổng thể đến chi tiết: dữ liệu chạy qua pipeline thế nào, số phận của một record,
vì sao cần "nền" của từng account, và model được train ra sao.

## 1. Dữ liệu chạy qua pipeline

```mermaid
flowchart LR
  csv["stream_sessions.csv<br/>4430 dòng"] -->|"đọc từng dòng"| prod["Producer<br/>thread đọc file"]
  prod -->|"đẩy vào"| q["Hàng đợi<br/>tối đa 1000"]
  q -.->|"đầy thì producer đứng chờ"| prod
  q -->|"lô ≤ 64"| sc["Scorer (xử lý theo lô)<br/>1 kiểm tra cấu trúc<br/>2 đánh dấu trường lỗi<br/>3 tính feature<br/>4 router + model<br/>5 so với ngưỡng → alert"]
  mdl["model.joblib"] -->|"nạp 1 lần lúc khởi động"| sc
  sc <-->|"đọc quá khứ, rồi ghi"| st["AccountState<br/>trong bộ nhớ"]
  sc --> ok["scored.jsonl<br/>điểm, route, alert"]
  sc --> dl["dead_letter.jsonl<br/>record hỏng nặng"]
```

Hai thread: một đọc file, một chấm điểm, nối bằng hàng đợi có giới hạn. Đường nét đứt là backpressure:
scorer chậm thì producer tự dừng, nên không mất record và không tốn thêm bộ nhớ. Model chỉ nạp một
lần; AccountState là thứ duy nhất scorer vừa đọc vừa ghi.

## 2. Số phận của một record

```mermaid
flowchart TD
  r["Một record từ hàng đợi"] --> c1{"Hỏng cấu trúc?<br/>session_id trống, thiếu hoặc thừa cột"}
  c1 -->|"có"| dl["dead_letter.jsonl<br/>dừng ở đây, state không bị chạm"]
  c1 -->|"không"| c2{"Có trường lỗi?<br/>vd handshake là N/A"}
  f["Tính feature + cập nhật AccountState<br/>đúng một lần, theo thứ tự đến"]
  c2 -->|"có"| dg["Vẫn chấm điểm<br/>ghi degraded=true và issues"]
  dg --> f
  c2 -->|"không"| f
  f --> c3{"Account có ít nhất<br/>5 session trước?"}
  c3 -->|"chưa"| m1["Model chung<br/>route = cold_start"]
  c3 -->|"đủ"| c4{"Router: hồ sơ giống<br/>account xấu?"}
  c4 -->|"có"| m2["Model chung<br/>route = bad_profile"]
  c4 -->|"không"| m3["Model account thường<br/>route = normal"]
  m1 --> th["risk_score ≥ ngưỡng của route đó?<br/>alert = true hoặc false"]
  m2 --> th
  m3 --> th
```

Chỉ có hai chỗ rẽ làm record khác đi: hỏng cấu trúc thì vào dead letter, có trường lỗi thì vẫn được
chấm nhưng bị gắn cờ. Còn lại record nào cũng ra một điểm, và `route` cho biết điểm đó do model nào
chấm. Mỗi model có ngưỡng riêng vì điểm của hai model không cùng thang.

## 3. "Nền" của account: lệch so với chính nó

Số liệu ví dụ để minh hoạ, không phải dữ liệu thật.

| | session 1 | 2 | 3 | 4 | 5 | **6** | 7 |
|---|---|---|---|---|---|---|---|
| handshake (ms) | 210 | 190 | 230 | 200 | 220 | **400** | 215 |
| nền = trung bình các session trước | chưa đủ 5 | – | – | – | – | **210** | 242 |
| lệch = giá trị − nền | 0 | 0 | 0 | 0 | 0 | **+190** | −27 |

"Nền" là trung bình của các session đứng trước, không tính session đang xét. Session 6 vọt lên 400ms so
với thói quen 210ms của chính account này, nên feature lệch là +190 và model thấy tín hiệu. Cùng 400ms
ở một account vốn quen 400ms thì lệch bằng 0. Con số 242 ở session 7 là trung bình của sáu session
trước, kể cả cú 400ms.

## 4. Training tạo ra model thế nào

```mermaid
flowchart LR
  a["sessions_train.csv<br/>15.368 dòng, đã xáo"] --> b["Sắp theo event_ts<br/>để quá khứ đúng nghĩa"]
  b --> c["Tính feature<br/>cùng code với pipeline"]
  c --> d["CV chia theo account<br/>5 seed, v1 so với v2"]
  d --> e["Chọn ngưỡng<br/>mỗi model một ngưỡng"]
  e --> f["Train lần cuối<br/>lưu model.joblib"]
```

Bước quan trọng nhất là "Tính feature": training và pipeline dùng chung đúng một đoạn code, nên số liệu
lúc train và lúc chạy thật không bị lệch nhau. Bước CV chia theo account vì stream có account chưa từng
thấy; chia ngẫu nhiên sẽ làm model trông tốt hơn thực tế.
