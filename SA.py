import random
import math
import time
import matplotlib.pyplot as plt

# ===========================
# CẤU HÌNH DỮ LIỆU
# ===========================
soPhong = 10
soBacSi = 30
soNgay = 30
soCa = 2
gioiHanCa = 25

# ===========================
# TRỌNG SỐ PHẠT
# ===========================
phatChuyenMon = 90
phatNghiPhep = 100
phatTrungCa = 200
phatQuaTai = 70
phatCanBang = 40

# ===========================
# DANH SÁCH BÁC SĨ & PHÒNG
# ===========================
danhSachBacSi = [f"BS{i+1}" for i in range(soBacSi)]
chuyenMonBacSi = [random.randint(1, 3) for _ in range(soBacSi)]

danhSachPhong = [f"Phong{i+1}" for i in range(soPhong)]
chuyenMonPhong = [random.randint(1, 3) for _ in range(soPhong)]

# ===========================
# NGÀY NGHỈ PHÉP
# ===========================
ngayNghiPhep = {
    i: set(random.sample(range(soNgay), 3))
    for i in range(soBacSi)
}

# ===========================
# HÀM ĐÁNH GIÁ LỊCH
# ===========================
def danhGiaLich(lich):
    diem = 0
    demCa = [0] * soBacSi
    loiChuyenMon = loiNghiPhep = loiTrungCa = loiQuaTai = 0

    for ngay in range(soNgay):
        for ca in range(soCa):
            bacSiTrongCa = set()
            for phong in range(soPhong):
                bacSi = lich[ngay][ca][phong]
                demCa[bacSi] += 1

                if chuyenMonBacSi[bacSi] != chuyenMonPhong[phong]:
                    diem += phatChuyenMon
                    loiChuyenMon += 1

                if ngay in ngayNghiPhep[bacSi]:
                    diem += phatNghiPhep
                    loiNghiPhep += 1

                if bacSi in bacSiTrongCa:
                    diem += phatTrungCa
                    loiTrungCa += 1
                else:
                    bacSiTrongCa.add(bacSi)

    for i in range(soBacSi):
        if demCa[i] > gioiHanCa:
            diem += (demCa[i] - gioiHanCa) * phatQuaTai
            loiQuaTai += 1

    chenhlech = max(demCa) - min(demCa)
    diem += chenhlech * phatCanBang

    return diem, demCa, loiChuyenMon, loiNghiPhep, loiTrungCa, loiQuaTai

# ===========================
# TẠO LỊCH NGẪU NHIÊN
# ===========================
def taoLichNgauNhien():
    lich = []
    for ngay in range(soNgay):
        ngayLich = []
        for ca in range(soCa):
            bacSi = list(range(soBacSi))
            random.shuffle(bacSi)
            caLich = bacSi[:soPhong]
            ngayLich.append(caLich)
        lich.append(ngayLich)
    return lich

# ===========================
# TẠO LÂN CẬN
# ===========================
def taoLanCan(lich):
    lichMoi = [[row[:] for row in ngay] for ngay in lich]
    ngay = random.randrange(soNgay)
    ca = random.randrange(soCa)

    if random.random() < 0.5:
        phong = random.randrange(soPhong)
        bacSiTrongCa = set(lichMoi[ngay][ca])
        conLai = list(set(range(soBacSi)) - bacSiTrongCa)
        if conLai:
            lichMoi[ngay][ca][phong] = random.choice(conLai)
    else:
        p1, p2 = random.sample(range(soPhong), 2)
        lichMoi[ngay][ca][p1], lichMoi[ngay][ca][p2] = (
            lichMoi[ngay][ca][p2],
            lichMoi[ngay][ca][p1]
        )
    return lichMoi

# ===========================
# THUẬT TOÁN SA
# ===========================
def thuatToanSA(lichKhoiTao):
    T, alpha = 1000.0, 0.99
    lich = [[row[:] for row in ngay] for ngay in lichKhoiTao]
    diem, *_ = danhGiaLich(lich)
    lichTotNhat, diemTotNhat = lich, diem

    lichSu = []

    soVongLap = 12000
    for i in range(soVongLap):
        lichMoi = taoLanCan(lich)
        diemMoi, *_ = danhGiaLich(lichMoi)
        delta = diemMoi - diem

        if delta <= 0 or random.random() < math.exp(-delta / T):
            lich, diem = lichMoi, diemMoi
            if diem < diemTotNhat:
                lichTotNhat, diemTotNhat = lich, diem
        T *= alpha
        lichSu.append(diemTotNhat)

    return lichTotNhat, diemTotNhat, lichSu

# ===========================
# CHẠY THUẬT TOÁN SA
# ===========================
lichKhoiTao = taoLichNgauNhien()
batDau = time.time()
_, diemSA, lichSuSA = thuatToanSA(lichKhoiTao)
thoiGian = time.time() - batDau

print("\n=== KẾT QUẢ SA ===")
print("Điểm =", diemSA, ", Thời gian =", round(thoiGian, 4), "s")

# Vẽ biểu đồ hội tụ
plt.figure(figsize=(10,6))
plt.plot(range(len(lichSuSA)), lichSuSA, color="blue", label="SA")
plt.title("Hội tụ của Simulated Annealing (SA)")
plt.xlabel("Vòng lặp")
plt.ylabel("Điểm tốt nhất")
plt.legend()
plt.grid(True)
plt.show()
