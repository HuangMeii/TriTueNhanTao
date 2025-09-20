import random
import time
import numpy as np
import matplotlib.pyplot as plt

# ========== CẤU HÌNH BÀI TOÁN ==========
soBacSi = 60
soNgay = 14
caMoiNgay = 3
soPhongMoiCa = 8
tongSoSlot = soNgay * caMoiNgay * soPhongMoiCa

gioiHanCaMoiBacSi = 25
gioiHanCaLienTiep = 2
loaiKyNang = ['A', 'B', 'C']

BASE_RANDOM_SEED = 42

# ========== KHỞI TẠO DỮ LIỆU ==========
random.seed(BASE_RANDOM_SEED)
np.random.seed(BASE_RANDOM_SEED)

kyNangBacSi = np.array([random.choice(loaiKyNang) for _ in range(soBacSi)])
soThichBacSi = np.array([random.uniform(0, 1) for _ in range(soBacSi)])

kyNangYeuCauSlot = []
for d in range(soNgay):
    for s in range(caMoiNgay):
        if s == 2:
            req = random.choices(loaiKyNang, weights=[0.5, 0.3, 0.2])[0]
        else:
            req = random.choices(loaiKyNang, weights=[0.3, 0.4, 0.3])[0]
        for r in range(soPhongMoiCa):
            kyNangYeuCauSlot.append(req)
kyNangYeuCauSlot = np.array(kyNangYeuCauSlot)

slotMoiNgay = caMoiNgay * soPhongMoiCa

# ========== THAM SỐ GA ==========
kichThuocQuanThe = 120
soTheHe = 150
kichThuocDauGia = 3
tiLeLaiGhep = 0.9
tiLeDotBien = 0.015

# ========== BIỂU DIỄN ==========
def taoCaThe():
    return np.random.randint(0, soBacSi, size=tongSoSlot, dtype=np.int16)

def taoQuanThe():
    return [taoCaThe() for _ in range(kichThuocQuanThe)]

# ========== HÀM FITNESS ==========
def danhGiaDoThichNghi(caThe):
    diem = 0.0
    kyNangGan = kyNangBacSi[caThe]
    diem += np.sum(kyNangGan == kyNangYeuCauSlot) * 1.0
    diem -= np.sum(soThichBacSi[caThe]) * 0.2

    demCa = np.bincount(caThe, minlength=soBacSi)
    vuotTai = demCa - gioiHanCaMoiBacSi
    phatVuotTai = np.sum(vuotTai[vuotTai > 0]) * 5.0

    chiSoSlot = np.arange(tongSoSlot)
    ngay = chiSoSlot // slotMoiNgay
    ca = (chiSoSlot % slotMoiNgay) // soPhongMoiCa
    chiSoNgayCa = ngay * caMoiNgay + ca

    tongNgayCa = soNgay * caMoiNgay
    hopChiSo = caThe.astype(np.int64) * tongNgayCa + chiSoNgayCa
    demHienDien = np.bincount(hopChiSo, minlength=soBacSi * tongNgayCa)
    maTranHienDien = demHienDien.reshape((soBacSi, tongNgayCa))
    maTranNhiPhan = (maTranHienDien > 0).astype(np.int8)

    phatLienTiep, phatNghiNgoi = 0.0, 0.0
    for bacSi in range(soBacSi):
        hienDien = maTranNhiPhan[bacSi]
        if hienDien.sum() == 0:
            continue
        diff = np.diff(np.concatenate(([0], hienDien, [0])))
        batDau = np.where(diff == 1)[0]
        ketThuc = np.where(diff == -1)[0]
        chay = ketThuc - batDau
        chayDai = chay[chay > gioiHanCaLienTiep]
        if chayDai.size > 0:
            phatLienTiep += np.sum((chayDai - gioiHanCaLienTiep) * 3.0)
        chiSoDem = np.arange(2, tongNgayCa, caMoiNgay)
        chiSoSang = np.arange(0, tongNgayCa, caMoiNgay)
        if tongNgayCa >= 4:
            caDem = hienDien[chiSoDem[:-1]]
            caSangHomSau = hienDien[chiSoSang[1:]]
            phatNghiNgoi += np.sum((caDem == 1) & (caSangHomSau == 1)) * 4.0

    phatDoLech = demCa.var() * 0.02
    tongPhat = phatVuotTai + phatLienTiep + phatNghiNgoi + phatDoLech
    return diem - tongPhat

# ========== TOÁN TỬ GA ==========
def chonDauGia(quanThe, doThichNghi):
    i = random.randrange(kichThuocQuanThe)
    totNhat = i
    for _ in range(kichThuocDauGia - 1):
        j = random.randrange(kichThuocQuanThe)
        if doThichNghi[j] > doThichNghi[totNhat]:
            totNhat = j
    return quanThe[totNhat].copy()

def laiGhep(cha, me):
    if random.random() > tiLeLaiGhep:
        return cha.copy(), me.copy()
    p1 = random.randint(0, tongSoSlot - 2)
    p2 = random.randint(p1 + 1, tongSoSlot - 1)
    con1, con2 = cha.copy(), me.copy()
    con1[p1:p2], con2[p1:p2] = me[p1:p2].copy(), cha[p1:p2].copy()
    return con1, con2

def dotBien(caThe):
    matNa = np.random.rand(tongSoSlot) < tiLeDotBien
    if matNa.any():
        caThe[matNa] = np.random.randint(0, soBacSi, size=matNa.sum())
    return caThe

# ========== ASA ==========
def ASA_tinhChinh_nhe(caThe, nhietBanDau=10.0, soBuoc=50):
    hienTai = caThe.copy()
    diemHienTai = danhGiaDoThichNghi(hienTai)

    for buoc in range(1, soBuoc + 1):
        moi = hienTai.copy()
        viTri = random.randrange(tongSoSlot)
        newDoc = random.randrange(soBacSi)
        moi[viTri] = newDoc

        diemMoi = danhGiaDoThichNghi(moi)
        deltaE = diemMoi - diemHienTai

        temp = nhietBanDau * max(0.001, 1.0 - (buoc / soBuoc))
        if deltaE > 0 or random.random() < np.exp(deltaE / temp):
            hienTai, diemHienTai = moi, diemMoi

    return hienTai, diemHienTai

# ========== HÀM CHẠY GA ==========
def chayGA(dungASA=False,
           chuKyTinhChinh=5,
           soBuocASA=50,
           nhietASA=10.0,
           topKRefine=3):
    random.seed(BASE_RANDOM_SEED)
    np.random.seed(BASE_RANDOM_SEED)

    batDau = time.time()
    quanThe = taoQuanThe()
    doThichNghi = np.array([danhGiaDoThichNghi(caThe) for caThe in quanThe])

    lichSuTotNhat, lichSuTrungBinh = [], []
    diemTotNhat, caTheTotNhat = -1e9, None
    refineGenerations = []

    for theHe in range(soTheHe):
        quanTheMoi = []
        elite = np.argsort(doThichNghi)[-2:]
        for idx in elite:
            quanTheMoi.append(quanThe[idx].copy())
        while len(quanTheMoi) < kichThuocQuanThe:
            cha = chonDauGia(quanThe, doThichNghi)
            me = chonDauGia(quanThe, doThichNghi)
            con1, con2 = laiGhep(cha, me)
            con1, con2 = dotBien(con1), dotBien(con2)
            quanTheMoi.append(con1)
            if len(quanTheMoi) < kichThuocQuanThe:
                quanTheMoi.append(con2)
        quanThe = quanTheMoi
        doThichNghi = np.array([danhGiaDoThichNghi(caThe) for caThe in quanThe])

        if dungASA and (theHe % chuKyTinhChinh == 0) and theHe > 0:
            topK = max(1, min(topKRefine, kichThuocQuanThe))
            topIdx = np.argsort(doThichNghi)[-topK:]
            improved = False
            for idx in topIdx:
                tinhChinh, diemTinhChinh = ASA_tinhChinh_nhe(quanThe[idx], nhietBanDau=nhietASA, soBuoc=soBuocASA)
                if diemTinhChinh > doThichNghi[idx]:
                    quanThe[idx] = tinhChinh
                    doThichNghi[idx] = diemTinhChinh
                    improved = True
            if improved:
                refineGenerations.append(theHe)

        idxTotNhatTheHe = np.argmax(doThichNghi)
        diemTotNhatTheHe = doThichNghi[idxTotNhatTheHe]
        diemTrungBinh = doThichNghi.mean()
        lichSuTotNhat.append(diemTotNhatTheHe)
        lichSuTrungBinh.append(diemTrungBinh)
        if diemTotNhatTheHe > diemTotNhat:
            diemTotNhat = diemTotNhatTheHe
            caTheTotNhat = quanThe[idxTotNhatTheHe].copy()

    tongThoiGian = time.time() - batDau
    return diemTotNhat, tongThoiGian, lichSuTotNhat, lichSuTrungBinh, refineGenerations

# ========== THỰC NGHIỆM ==========
random.seed(BASE_RANDOM_SEED)
np.random.seed(BASE_RANDOM_SEED)
totNhatGA, thoiGianGA, lichSuGA, lichSuTBGA, _ = chayGA(dungASA=False)

random.seed(BASE_RANDOM_SEED)
np.random.seed(BASE_RANDOM_SEED)
totNhatHybrid, thoiGianHybrid, lichSuHybrid, lichSuTBHybrid, refineGens = chayGA(
    dungASA=True, chuKyTinhChinh=5, soBuocASA=50, nhietASA=10.0, topKRefine=3
)

print("\n========= SO SÁNH HIỆU NĂNG =========")
print(f"GA thuần        → Điểm: {totNhatGA:.2f}, Thời gian: {thoiGianGA:.2f}s")
print(f"GA + ASA hybrid → Điểm: {totNhatHybrid:.2f}, Thời gian: {thoiGianHybrid:.2f}s")
print("=====================================\n")

# ========== VẼ BIỂU ĐỒ ==========
gens = np.arange(1, soTheHe + 1)

plt.figure(figsize=(12,6))
plt.plot(gens, lichSuGA, label='GA thuần', color='blue', linewidth=1.7)
plt.plot(gens, lichSuHybrid, label='GA + ASA', color='red', linewidth=1.7)

for rg in refineGens:
    plt.axvline(rg+1, color='green', linestyle=':', alpha=0.6)
    plt.scatter([rg+1], [lichSuHybrid[rg]], color='green', s=30)

plt.title('So sánh GA thuần vs GA+ASA')
plt.xlabel('Thế hệ')
plt.ylabel('Fitness tốt nhất')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
