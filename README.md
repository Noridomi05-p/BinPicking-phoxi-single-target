Tải môi trường theo file requirements.txt 
Trong dự án ip robot là 192.168.137.100 và ip camera 192.168.0.2
Nên ip máy tính trong dự án là 192.168.137.50 subnet 255.255.255.0
			192.168.0.51 subnet 255.255.255.0
Chạy file 	python scripts/07_run_live.py
Để thiết lập roi.
Vẽ vùng cho phép nhận vật
1.  Nhấn r. Nếu đường viền cũ đã khép kín, nhấn c để vẽ lại. Khi cửa sổ vẽ tự mở lần đầu, bắt đầu luôn từ bước chọn đỉnh.
2.  Bấm chuột trái lần lượt theo mép trong của miệng thùng, theo một chiều quanh thùng. Chọn ít nhất ba đỉnh. Không để đường viền cắt chéo hoặc bao lấy mặt bàn và thành ngoài.
3.  Nhấn Enter hoặc chuột phải để khép vùng. Quan sát phần phủ vàng rồi nhấn s để lưu vào config/bin_roi.json. Nhấn u để mở lại đường đã khép hoặc lùi một điểm. Esc hủy lần chỉnh.
 
Minh họa vùng roi
Mở hiệu chỉnh camera–BASE và tạo phiên
Chương trình ảnh bàn cờ với tư thế mặt bích robot để đổi tọa độ từ camera sang hệ đế robot (BASE). Giao diện toàn khung ảnh nên vẫn thấy các vùng ngoài thùng sau khi chỉnh ROI.
python scripts/16_calibrate_gui.py


Chuẩn bị bảng và kiểm tra các ô trong tab 1. Thiết lập
1.  Cố định PhoXi so với đế robot. Gá cứng bảng bàn cờ phẳng vào cụm robot. Giữ nguyên cách gá và dấu gốc trong cả phiên.
2.  Đối chiếu Camera ID. Đếm số giao điểm bên trong theo cột và hàng rồi đo cạnh một ô trên bản in bằng mm.
 
Tab Thiết lập sau khi nhập thông số của bàn cờ
Chụp một mẫu và nhập tư thế mặt bích
Mỗi dòng trong danh sách mẫu ghép một ảnh với sáu số đọc từ bảng dạy tại đúng thời điểm chụp. XYZABC nhập theo bảng dạy.
 
Tab Thu mẫu với ảnh và tư thế
Lặp lại các thao tác sau cho từng tư thế.
Thu hai kiểu mẫu là tính và kiểm chứng



 
Số kiểm chứng của nhóm
Tính toán và kiểm chứng
Sau khi thu mẫu xong chuyển qua tab tính toán, trong lúc tính giữ nguyện hiện trạng robot, nếu mẫu nào bị báo không hợp thu mẫu lại và bỏ mẫu lỗi đi.
 
Sau khi tính xong bấm xuất file json và đưa vào dự án.
Đầu ra là phoxi_camera_to_base.json.

Chạy chương trình giắp tự động
Chạy 		python scripts/21_run_continuous.py 
Trong giao diện sẽ có 3 tab, tab đầu tiên là tab dùng để chạy vận hành có số lận chạy giắp của hệ thống nhưng trước khi chạy tab này sẽ phải vào 2 tab kia trước.



Tab Mã task writer. 
Trong đây là tab đã lưu sẵn đoạn mã dùng để chạy doosan trên task writer.
Với một đoạn dán vào customcode trước mainsub và một đoạn customcode trong mainsub.
 
Và cuối cùng là tab camera ở đây sẽ cần thiết lập thống sô camera và nền thùng khi không có vật thể.
 

Khi chỉnh sửa xong hoàn thành việc ở 2 tab thì qua lại tab vận hành và bấm bắt đầu chương trình cũng như bấm bắt đầu ở trên bảng điều khiển robot.
Lưu ý: số lần chạy chương trình trên máy tính nên để bằng trên bảng điều khiển.
