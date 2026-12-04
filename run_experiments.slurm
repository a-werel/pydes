#!/bin/bash
#SBATCH --job-name=pydes_ecdf      # nazwa zadania
#SBATCH --output=job-%j.out        # plik wyjściowy (stdout)
#SBATCH --error=job-%j.err         # plik błędów (stderr)
#SBATCH --partition=cpu            # nazwa partycji
#SBATCH --nodes=1                  # liczba węzłów
#SBATCH --ntasks=1                 # liczba zadań (jeden proces Pythona z multiprocessing)
#SBATCH --cpus-per-task=128        # cały węzeł h51-h53 = rozmiar puli procesów
#SBATCH --mem=64G                  # pamięć RAM (128 workerów x ~0.3 GB + zapas)
#SBATCH --time=04:00:00            # maksymalny czas wykonania (szacunek ~1 h przy 128 workerach + zapas)

# --- Polecenia do wykonania ---
set -euo pipefail

# Wyniki w katalogu domowym
export PYDES_RESULTS_DIR="$HOME/pydes_results"
export MPLBACKEND=Agg              # rysowanie bez ekranu
# numpy nie może odpalać własnych wątków w każdym z 128 workerów
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# home jest na NFS: uv kopiuje pliki pakietów do .venv zamiast robić twarde dowiązania do cache
export UV_LINK_MODE=copy

# Wyniki są dopisywane do plików, więc stare wyniki pomieszałyby się z nowymi
if [ -d "$PYDES_RESULTS_DIR" ] && [ -n "$(ls -A "$PYDES_RESULTS_DIR")" ]; then
    echo "Katalog $PYDES_RESULTS_DIR nie jest pusty - przenieś lub usuń stare wyniki." >&2
    exit 1
fi
mkdir -p "$PYDES_RESULTS_DIR"

cd "$SLURM_SUBMIT_DIR"             # katalog projektu, z którego zrobiono sbatch

# cecpy (benchmark CEC2017 w C++) jest na PyPI tylko jako źródła i kompiluje się przy
# pierwszej instalacji - wymaga g++ >= 14 (C++23). Najlepiej raz zrobić `uv sync` na węźle
# logowania (ewentualnie po `module load gcc`), wtedy tutaj nic się już nie kompiluje.
if ! uv run --frozen --no-editable python -c "import cecpy" >/dev/null 2>&1; then
    gxx_major=$("${CXX:-g++}" -dumpversion | cut -d. -f1)
    if [ "$gxx_major" -lt 14 ]; then
        echo "cecpy nie jest zainstalowany, a ${CXX:-g++} ma wersję $gxx_major (potrzebna >= 14)." >&2
        echo "Załaduj nowszy kompilator (np. module load gcc) i zrób uv sync przed sbatch." >&2
        exit 1
    fi
fi

# --no-editable: pydes instalowany jako zwykła kopia w .venv (jak cecpy), a nie jako ścieżka
# w pliku pydes.pth - ta ścieżka nie działa na węzłach obliczeniowych (ModuleNotFoundError: pydes).
# Kopia jest odświeżana przy każdym uruchomieniu, więc zawsze odpowiada aktualnemu kodowi z src/.
uv sync --frozen --no-editable
if ! uv run --frozen --no-editable python -c "import pydes, cecpy"; then
    echo "Nie da się zaimportować pydes/cecpy na węźle $(hostname)." >&2
    exit 1
fi

echo "Start: $(date), węzeł: $(hostname), CPU: $SLURM_CPUS_PER_TASK"

# Uruchamia main() z src/pydes/__init__.py (entry point "pydes" z pyproject.toml)
uv run --frozen --no-editable pydes

echo "Koniec: $(date)"
