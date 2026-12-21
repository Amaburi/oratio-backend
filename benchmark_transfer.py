"""Frozen out-of-domain synthetic cases, scored separately from the original suite."""
import asyncio
import sys
from pathlib import Path
import benchmark_0913 as bench

NEW = {
    "Transportasi": [
        "Waktu tunggu penumpang diukur di halte pusat kota pada hari kerja.",
        "Interval kedatangan bus dihitung dari catatan perjalanan setiap rute.",
        "Perubahan jadwal bus dievaluasi dengan membandingkan median waktu tunggu sebelum dan sesudah penerapan.",
        "Perjalanan yang batal tidak disertakan dalam perhitungan interval kedatangan.",
    ],
    "Pendidikan": [
        "Efektivitas pembelajaran kolaboratif dinilai melalui tes pemahaman bacaan.",
        "Kelas eksperimen dan kelas pembanding diajar oleh guru yang berbeda.",
        "Nilai awal dan akhir dibandingkan untuk menilai kemajuan setiap siswa.",
        "Analisis hanya mencakup siswa yang mengikuti kedua tes.",
    ],
    "Energi": [
        "Konsumsi listrik gedung dipantau melalui meter harian sebelum dan sesudah penggantian lampu.",
        "Penghematan listrik dihitung dari selisih konsumsi bulanan.",
        "Jumlah penghuni gedung dicatat dari daftar hadir pegawai.",
        "Jam operasional gedung berubah selama periode pengamatan.",
    ],
    "Bahasa": [
        "Kualitas terjemahan otomatis dinilai oleh dua penerjemah profesional.",
        "Kesalahan terjemahan dikelompokkan menurut perubahan makna dan kelancaran bahasa.",
        "Penilai mendiskusikan perbedaan penilaian sampai mencapai kesepakatan.",
        "Teks pengujian dipilih dari artikel berita berbahasa Indonesia.",
    ],
}
NOTES = {
    "Transportasi":"Catatan waktu tunggu tidak mencakup penumpang yang meninggalkan halte sebelum bus tiba.",
    "Pendidikan":"Kelas pembanding sudah terbentuk sebelum tes awal. Penempatan siswa mengikuti jadwal sekolah.",
    "Energi":"Periode setelah penggantian lampu mencakup hari libur panjang. Gedung juga memakai pendingin ruangan.",
    "Bahasa":"Kedua penerjemah menerima pedoman yang sama. Identitas mesin terjemahan disembunyikan.",
}


if __name__=="__main__":
    # This entrypoint accepts only the synthetic fixtures above, never uploaded decks.
    original_generate = bench.ex.generate

    async def trace_synthetic(exam, stats, system, data, schema, budget):
        if "--experiment-recovery" in sys.argv[2:]:
            stats["_benchmark_recovery"] = True
        result = await original_generate(exam, stats, system, data, schema, budget)
        if not exam.history and isinstance(result,dict):
            print("SYNTHETIC_CARDS",exam.title,str(result.get("cards"))[:900],flush=True)
        return result

    bench.ex.generate = trace_synthetic
    asyncio.run(bench.main(Path(sys.argv[1]),decks=NEW,passages=NOTES,controls=False))
