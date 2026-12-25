"""Tool kalkulator PPh final 0,5% untuk UMKM (deterministik, bukan tebakan LLM)."""

from __future__ import annotations

from langchain_core.tools import tool

BATAS_OMZET = 4_800_000_000
BEBAS_PAJAK_OP = 500_000_000
TARIF = 0.005


def _rupiah(n: float) -> str:
    return "Rp" + f"{int(round(n)):,}".replace(",", ".")


def _parse_int(value: object) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    digits = "".join(ch for ch in str(value) if ch.isdigit())
    if not digits:
        raise ValueError("omzet tidak valid")
    return int(digits)


@tool
def hitung_pph_final(omzet_tahunan: int, jenis_wp: str = "orang_pribadi") -> str:
    """Hitung estimasi PPh final 0,5% dari omzet tahunan Wajib Pajak UMKM.

    Gunakan tool ini setiap kali pengguna memberikan angka omzet dan menanyakan
    berapa PPh final yang terutang. Jangan menghitung di kepala.

    Args:
        omzet_tahunan: Total peredaran bruto (omzet) dalam 1 tahun pajak, dalam rupiah.
        jenis_wp: "orang_pribadi" atau "badan" (perseroan perorangan/koperasi).
    """
    try:
        omzet = _parse_int(omzet_tahunan)
    except ValueError:
        return "Error: omzet_tahunan harus berupa angka rupiah, misalnya 600000000."

    jenis = (jenis_wp or "orang_pribadi").strip().lower()
    is_badan = jenis in ("badan", "perseroan", "perseroan perorangan", "pt", "koperasi", "badan usaha")

    if omzet < 0:
        return "Error: omzet tidak boleh negatif."

    if omzet > BATAS_OMZET:
        return (
            f"Omzet setahun {_rupiah(omzet)} MELEBIHI batas {_rupiah(BATAS_OMZET)}. "
            "Berdasarkan PP 20/2026 Pasal 57 ayat (1), Wajib Pajak tidak memenuhi kriteria "
            "peredaran bruto tertentu untuk PPh final 0,5%."
        )

    if is_badan:
        kena_pajak = omzet
        pph = TARIF * kena_pajak
        langkah = (
            f"Jenis WP: badan (perseroan perorangan/koperasi) -> tidak ada pengurang Rp500 juta.\n"
            f"Omzet setahun: {_rupiah(omzet)}.\n"
            f"Dasar pengenaan: {_rupiah(kena_pajak)}.\n"
            f"PPh final = 0,5% x {_rupiah(kena_pajak)} = {_rupiah(pph)} per tahun."
        )
    else:
        bebas = min(omzet, BEBAS_PAJAK_OP)
        kena_pajak = omzet - bebas
        pph = TARIF * kena_pajak
        langkah = (
            f"Jenis WP: orang pribadi -> bagian omzet sampai Rp500.000.000 tidak dikenai PPh "
            f"(PP 55/2022 Pasal 60 ayat (2)).\n"
            f"Omzet setahun: {_rupiah(omzet)}.\n"
            f"Omzet tidak kena pajak: {_rupiah(bebas)}.\n"
            f"Dasar pengenaan: {_rupiah(omzet)} - {_rupiah(bebas)} = {_rupiah(kena_pajak)}.\n"
            f"PPh final = 0,5% x {_rupiah(kena_pajak)} = {_rupiah(pph)} per tahun."
        )

    return (
        f"Hasil kalkulator PPh final (estimasi):\n{langkah}\n"
        f"Catatan: ini estimasi tahunan; penyetoran dilakukan per masa pajak sesuai ketentuan."
    )
