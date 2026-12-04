#!/bin/bash
#SBATCH --job-name=pydes_ecdf      # nazwa zadania
#SBATCH --output=job-%j.out        # plik wyjściowy (stdout)
#SBATCH --error=job-%j.err         # plik błędów (stderr)
#SBATCH --partition=cpu            # nazwa partycji
#SBATCH --nodes=1                  # liczba węzłów
#SBATCH --ntasks=1                 # liczba zadań (jeden proces Pythona z multiprocessing)
#SBATCH --cpus-per-task=128        # cały węzeł h51-h53 = rozmiar puli procesów
#SBATCH --mem=64G                  # pamięć RAM (128 workerów x ~0.3 GB + zapas)
#SBATCH --time=24:00:00            # maksymalny czas wykonania (szacunek ~4-6 h + zapas)

# --- Polecenia do wykonania ---
set -euo pipefail

# Wyniki w katalogu domowym
export PYDES_RESULTS_DIR="$HOME/pydes_results"
export MPLBACKEND=Agg              # rysowanie bez ekranu
# numpy nie może odpalać własnych wątków w każdym z 128 workerów
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Wyniki są dopisywane do plików, więc stare wyniki pomieszałyby się z nowymi
if [ -d "$PYDES_RESULTS_DIR" ] && [ -n "$(ls -A "$PYDES_RESULTS_DIR")" ]; then
    echo "Katalog $PYDES_RESULTS_DIR nie jest pusty - przenieś lub usuń stare wyniki." >&2
    exit 1
fi
mkdir -p "$PYDES_RESULTS_DIR"

cd "$SLURM_SUBMIT_DIR"             # katalog projektu, z którego zrobiono sbatch
echo "Start: $(date), węzeł: $(hostname), CPU: $SLURM_CPUS_PER_TASK"

# Uruchamia main() z src/pydes/__init__.py (entry point "pydes" z pyproject.toml)
uv run pydes

echo "Koniec: $(date)"
