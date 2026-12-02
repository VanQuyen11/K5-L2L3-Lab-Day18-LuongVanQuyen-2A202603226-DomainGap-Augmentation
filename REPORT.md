# Báo cáo Day 18

Mã số: 2A202603226
Level: L2
Link fork GitHub: https://github.com/VanQuyen11/K5-L2L3-Lab-Day18-LuongVanQuyen-2A202603226-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân Windows, Intel Core i5-11400H, CPU. Python 3.14.10, Ultralytics 8.4.214, PyTorch 2.15.0+cpu và Pillow 11.3.0 trong .venv. Dùng seed 0 cho tất cả các lượt.

## 1. Dữ liệu và rà nhãn

Bộ dữ liệu gồm 30 ảnh train thật, 24 ảnh thật để so cấu hình, 448 ảnh train synthetic và 24 ảnh đánh giá synthetic. Hai lớp là person và car. Đã xem đủ 54 ảnh thật cùng các vùng phóng to, đối chiếu nhãn YOLO26x và xuất XML CVAT. Vật thể nhỏ, tối hoặc bị che vẫn có thể có sai số về lớp và biên box.

Labels thống kê tập test giữ 125, chỉnh 0, thêm 0, xóa 18 box, còn 104 car và 21 person. Tập train giữ 145, chỉnh 0, thêm 3, xóa 32 box, còn 137 car và 11 person. Ở r058.jpg, một box người quá ngắn đã được mở rộng và hai người đi bộ được bổ sung. Do IoU với box cũ dưới 0,5, công cụ tính thao tác mở rộng này thành một lần xóa và một lần thêm.

Đã loại box nhận nhầm nắp capo của xe gắn camera, ví dụ r019.jpg và r045.jpg. Người đi xe đạp ở r012.jpg, r033.jpg và r073.jpg được loại khỏi person. Ở r028.jpg, phần xe buýt ở mép trái cùng box trùng của nó được loại. Trường hợp khó là hai xe chồng lấp tại r077.jpg. Sau khi phóng to, phần trên và bên phải của xe phía sau vẫn nhìn thấy, nên giữ box của hai xe. Xe tải giao hàng ở r011.jpg và r053.jpg được giữ theo quy tắc car của bài. Người ngồi ở r063.jpg được loại theo định nghĩa người đi bộ hoặc đứng. Hai ảnh tổng hợp nhãn đã xuất là results/test_labels.jpg và results/train_labels.jpg.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 63.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 54.9 | 62.7 | 47.0 | 84.4 |
| synth_only | 36.7 | 47.0 | 26.4 | 99.8 |

Baseline chỉ dùng synthetic đạt 99,8 AP50 trên ảnh mô phỏng và 36,7 trên ảnh thật, thấp hơn real_only 18,2 điểm. Domain gap là 99,8 trừ 36,7 bằng 63,1 điểm. Kết quả cho thấy điểm cao trên tập mô phỏng chưa phản ánh chất lượng trên ảnh thật trong dữ liệu này.

Trong results/synth_only_misses.jpg, ảnh r028.jpg có các người đi bộ phía trái và giữa khung hình mang box đỏ. Nhiều xe đỗ phía xa cũng bị bỏ sót. Ở r032.jpg, người đi bộ bên phải và xe nhỏ bên trái tiếp tục bị bỏ sót. Một cách giải thích từ quan sát là vật thể thật nhỏ, bị che và có độ tương phản thấp dưới bóng cây. Ảnh mô phỏng như data/images/test_synth/g001.jpg có người lớn hơn, nền đường thoáng và chất liệu, ánh sáng dựng khác ảnh camera thật. Cần thêm thử nghiệm để xác định mức đóng góp của từng khác biệt. AP50 được lấy từ bộ chấm của lab, recall và precision dùng ngưỡng tin cậy 0,25.

## 3. Quá trình thử nghiệm

Các lượt dùng imgsz 480, freeze 10 và mục tiêu 400 bước. Ảnh synthetic được chọn theo thứ tự hash của seed 0 và mã ảnh. Lượt thu1 lấy 200 ảnh, thu2 đến thu4 dùng cùng 100 ảnh đầu của danh sách đó. Các lượt này dùng cả ngày, đêm, mưa và sương, chưa lọc theo thời tiết hoặc dùng danh sách loại ảnh thủ công. Dữ liệu train được liệt kê trong datasets/<tên>/train.txt. Mọi phép biến đổi đều thực hiện trong lúc train qua cấu hình augment.

**thu1.** Giả thuyết là thêm 200 ảnh synthetic vào 30 ảnh thật sẽ tăng tính đa dạng. So với real_only, chỉ thay đổi số ảnh synthetic từ 0 lên 200. AP50 thật đạt 53,5, giảm 1,4 điểm. AP50 car tăng lên 67,5 nhưng person giảm xuống 39,6. Kết quả này dẫn tới thử giảm lượng synthetic trong thu2 để kiểm tra ảnh hưởng của tỉ lệ trộn.

**thu2.** Giả thuyết là giảm synthetic từ 200 xuống 100 ảnh sẽ giảm ảnh hưởng domain gap. AP50 thật đạt 52,8, giảm thêm 0,7 điểm so với thu1, với car 66,6 và person 38,9. Trong lượt chạy này, giảm lượng synthetic chưa cải thiện điểm. Giữ bộ 100 ảnh này cho thu3 để kiểm tra tác động của lật ngang trên cùng dữ liệu.

**thu3.** Thêm fliplr 0,5 vào thu2 với giả thuyết rằng đổi hướng ảnh sẽ giúp nhận diện vật thể ở nhiều hướng. AP50 thật tăng lên 55,7, cao hơn thu2 2,9 điểm và real_only 0,8 điểm. Car đạt 67,9 và person đạt 43,5. Đây là cấu hình đầu tiên vượt baseline về AP50 chung trong chuỗi thử. Giữ lật ngang và thêm mosaic trong thu4 để kiểm tra tác động của ghép cảnh.

**thu4.** Thêm mosaic 0,5 vào thu3 với giả thuyết rằng thay đổi bố cục và kích thước vật thể sẽ giúp phát hiện vật thể nhỏ. AP50 thật đạt 59,7, tăng 4,0 điểm so với thu3. Car đạt 69,9 và person đạt 49,4. Chọn thu4 vì đạt AP50 thật cao nhất trong sáu lượt đã chạy. Cấu hình có 24 epoch và close_mosaic bằng 5, nên mosaic được tắt trong 5 epoch cuối.

Đã xem ảnh batch và ảnh bỏ sót của từng lượt. Trong results/thu2_batch.jpg, ảnh thật r059.jpg có xe và box ở vị trí ban đầu. Trong results/thu3_batch.jpg, r059.jpg được lật ngang và box đi theo đúng vị trí xe. Vật thể vẫn nhận ra được. results/thu4_batch.jpg có các ô ghép nhiều cảnh, một số vật thể ở mép ô bị cắt và box theo phần ảnh còn hiển thị. Các ví dụ này cho thấy phép biến đổi đã được áp dụng. Trong results/thu4_misses.jpg, r028.jpg vẫn còn nhiều xe nhỏ bị bỏ sót và r026.jpg còn người trong bóng cây bị bỏ sót. Ở r024.jpg, một người được tìm thấy, người còn lại vẫn mang box đỏ. Ảnh batch chỉ minh họa một phần dữ liệu huấn luyện.

Lab làm tròn số epoch để đạt ít nhất mục tiêu số bước. Theo số batch mỗi epoch, real_only chạy 400 bước, synth_only 448 bước, thu1 406 bước và thu2 đến thu4 mỗi lượt 408 bước. Khi so lượng synthetic, thay đổi này cùng số lần gặp mỗi ảnh là một giới hạn của phép so sánh. Với ba lượt thu2, thu3 và thu4, dữ liệu và lịch train có cùng kích thước.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 54.9 | 62.7 | 47.0 | 56.0 | 72.2 | 84.4 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 36.7 | 47.0 | 26.4 | 32.0 | 88.9 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 59.7 | 69.9 | 49.4 | 56.8 | 75.5 | 99.7 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 55.7 | 67.9 | 43.5 | 56.8 | 69.6 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 53.5 | 67.5 | 39.6 | 56.8 | 71.7 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 52.8 | 66.6 | 38.9 | 60.0 | 75.8 | 99.8 |

Cấu hình đã chọn là **thu4**, lưu tại experiments/thu4.json. Cấu hình dùng 30 ảnh thật, 100 ảnh synthetic, fliplr 0,5, mosaic 0,5, imgsz 480 và freeze 10. AP50 thật đạt **59,7**, cao hơn real_only **4,8 điểm**. Car tăng 7,2 điểm và person tăng 2,4 điểm so với baseline. Recall đạt 56,8 và precision đạt 75,5. Những kết quả này cho thấy cấu hình trộn dữ liệu kết hợp lật ngang và mosaic có ích trên tập so cấu hình của bài.

Tất cả cấu hình được so và chọn trên cùng 24 ảnh thật, nên mức tăng 4,8 điểm có thể chịu ảnh hưởng của việc chọn cấu hình trên một tập nhỏ. Mới chạy một seed và bộ train thật chỉ có 11 nhãn person sau rà, nên chưa đo được độ biến động theo seed. Chưa có kết quả trên tập chấm riêng của Coach, vì vậy chưa kết luận về mức cải thiện trên tập đó. Dự đoán và số liệu của đủ sáu lượt được lưu trong results/ và results/test_synth/ để kiểm tra lại.
