# Phần C — cách đưa vào repo
Giải nén zip vào thư mục gốc repo (ghi đè `experiments/runner.py`; chỉ thêm 3 dòng, mặc định không đổi hành vi — xem `runner_patch.diff`), commit, rồi mở `notebooks/part_c_colab.ipynb` trên Colab.

Chạy test cục bộ: `python -m pytest tests/test_part_b.py tests/test_part_c.py -q` (28 test).
