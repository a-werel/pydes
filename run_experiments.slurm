#!/bin/bash
#SBATCH --job-name=pydes_ecdf      # nazwa zadania
#SBATCH --output=job-%j.out        # plik wyjściowy (stdout)
#SBATCH --error=job-%j.err         # plik błędów (stderr)
#SBATCH --partition=cpu            # nazwa partycji
#SBATCH --nodes=1                  # liczba węzłów
#SBATCH --ntasks=1                 # liczba zadań (jeden proces Pythona z multiprocessing)
#SBATCH --cpus-per-task=128        # cały węzeł h51-h53 = rozmiar puli procesów
#SBATCH --mem=64G                  # pamięć RAM (128 workerów x ~0.3 GB + zapas)
#SBATCH --time=04:00:00            # maksymalny czas wykonania (szacunek ~1 h na 3 warianty DES, ~1,7 h na 5, przy 128 workerach)

# --- Polecenia do wykonania ---
set -euo pipefail

# Wyniki w katalogu domowym
export PYDES_RESULTS_DIR="$HOME/pydes_results"
export MPLBACKEND=Agg              # rysowanie bez ekranu
# numpy nie może odpalać własnych wątków w każdym z 128 workerów
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# home jest na NFS: uv kopiuje pliki pakietów do .venv zamiast robić twarde dowiązania do cache
export UV_LINK_MODE=copy

# Warianty DES z argumentów sbatch, np. `sbatch run_experiments.slurm step` dogrywa tylko wariant
# step do istniejących wyników pozostałych (te same seedy). Bez argumentów: wszystkie warianty.
VARIANTS=("$@")

# Wyniki są dopisywane do plików, więc stare wyniki pomieszałyby się z nowymi
if [ -n "${PYDES_DIMS:-}" ]; then
    # tylko wybrane wymiary, np. sbatch --export=ALL,PYDES_DIMS=10 run_experiments.slurm [warianty]:
    # nie może być wyników tych wymiarów (dla podanych wariantów albo dla żadnego)
    IFS=',' read -ra DIMS_TO_RUN <<< "$PYDES_DIMS"
    for d in "${DIMS_TO_RUN[@]}"; do
        for variant in "${VARIANTS[@]:-}"; do
            if compgen -G "$PYDES_RESULTS_DIR/D${d}_*${variant:+_$variant}.txt" >/dev/null; then
                echo "W $PYDES_RESULTS_DIR są już wyniki D=$d ${variant:-} - usuń je albo przenieś." >&2
                exit 1
            fi
        done
    done
elif [ ${#VARIANTS[@]} -eq 0 ]; then
    if [ -d "$PYDES_RESULTS_DIR" ] && [ -n "$(ls -A "$PYDES_RESULTS_DIR")" ]; then
        echo "Katalog $PYDES_RESULTS_DIR nie jest pusty - przenieś lub usuń stare wyniki." >&2
        exit 1
    fi
else
    for variant in "${VARIANTS[@]}"; do
        if compgen -G "$PYDES_RESULTS_DIR/*_${variant}.txt" >/dev/null; then
            echo "W $PYDES_RESULTS_DIR są już wyniki wariantu $variant - usuń je albo przenieś." >&2
            exit 1
        fi
    done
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
# Kopia jest przebudowywana, gdy zmieni się którykolwiek plik w src/ ([tool.uv] cache-keys
# w pyproject.toml) - bez tego uv patrzy tylko na pyproject.toml i uruchamia stary kod.
uv sync --frozen --no-editable
# "from pydes import main", not "import pydes": a pydes directory without __init__.py
# (broken install) still imports, as an empty namespace package
if ! uv run --frozen --no-editable python -c "from pydes import main; import cecpy"; then
    echo "Nie da się zaimportować pydes/cecpy na węźle $(hostname)." >&2
    exit 1
fi

echo "Start: $(date), węzeł: $(hostname), CPU: $SLURM_CPUS_PER_TASK"

# Uruchamia main() z src/pydes/__init__.py (entry point "pydes" z pyproject.toml)
uv run --frozen --no-editable pydes "${VARIANTS[@]}"

echo "Koniec: $(date)"
