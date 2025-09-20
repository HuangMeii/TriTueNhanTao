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

    for ngay in range(soNgay):
        for ca in range(soCa):
            bacSiTrongCa = set()
            for phong in range(soPhong):
                bacSi = lich[ngay][ca][phong]
                demCa[bacSi] += 1

                if chuyenMonBacSi[bacSi] != chuyenMonPhong[phong]:
                    diem += phatChuyenMon

                if ngay in ngayNghiPhep[bacSi]:
                    diem += phatNghiPhep

                if bacSi in bacSiTrongCa:
                    diem += phatTrungCa
                else:
                    bacSiTrongCa.add(bacSi)

    for i in range(soBacSi):
        if demCa[i] > gioiHanCa:
            diem += (demCa[i] - gioiHanCa) * phatQuaTai

    chenhlech = max(demCa) - min(demCa)
    diem += chenhlech * phatCanBang

    return diem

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
    diem = danhGiaLich(lich)
    diemTotNhat = diem
    lichSu = []

    soVongLap = 12000
    for _ in range(soVongLap):
        lichMoi = taoLanCan(lich)
        diemMoi = danhGiaLich(lichMoi)
        delta = diemMoi - diem

        if delta <= 0 or random.random() < math.exp(-delta / T):
            lich, diem = lichMoi, diemMoi
            if diem < diemTotNhat:
                diemTotNhat = diem
        T *= alpha
        lichSu.append(diemTotNhat)

    return diemTotNhat, lichSu

# ===========================
# THUẬT TOÁN ASA
# ===========================
def thuatToanASA(lichKhoiTao):
    T0 = 1000.0
    c, d = 0.02, 1.5
    lich = [[row[:] for row in ngay] for ngay in lichKhoiTao]
    diem = danhGiaLich(lich)
    diemTotNhat = diem
    lichSu = []

    soVongLap = 12000
    for k in range(soVongLap):
        lichMoi = taoLanCan(lich)
        diemMoi = danhGiaLich(lichMoi)
        delta = diemMoi - diem

        T = T0 * math.exp(-c * (k ** (1.0 / d)))

        if delta <= 0 or random.random() < math.exp(-delta / T):
            lich, diem = lichMoi, diemMoi
            if diem < diemTotNhat:
                diemTotNhat = diem
        lichSu.append(diemTotNhat)

    return diemTotNhat, lichSu

# ===========================
# CHẠY VÀ SO SÁNH
# ===========================
lichKhoiTao = taoLichNgauNhien()

# SA
start = time.time()
bestSA, lichSuSA = thuatToanSA(lichKhoiTao)
timeSA = time.time() - start

# ASA
start = time.time()
bestASA, lichSuASA = thuatToanASA(lichKhoiTao)
timeASA = time.time() - start

print("\n=== SO SÁNH SA vs ASA ===")
print("SA:  Điểm =", bestSA,  ", Thời gian =", round(timeSA, 4), "s")
print("ASA: Điểm =", bestASA, ", Thời gian =", round(timeASA, 4), "s")

# Vẽ biểu đồ
plt.figure(figsize=(10,6))
plt.step(range(len(lichSuSA)), lichSuSA, where="mid", color="blue", label="SA")
plt.fill_between(range(len(lichSuSA)), lichSuSA, step="mid", alpha=0.3, color="blue")

plt.step(range(len(lichSuASA)), lichSuASA, where="mid", color="red", label="ASA")
plt.fill_between(range(len(lichSuASA)), lichSuASA, step="mid", alpha=0.3, color="red")

plt.title("So sánh SA vs ASA")
plt.xlabel("Vòng lặp")
plt.ylabel("Điểm tốt nhất")
plt.legend()
plt.grid(True)

chuThich = f"Thời gian chạy:\nSA = {timeSA:.4f} s\nASA = {timeASA:.4f} s"
plt.gcf().text(0.15, -0.1, chuThich, fontsize=10, ha="left")

plt.show()