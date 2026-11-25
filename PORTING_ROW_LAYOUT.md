# Przenoszenie kodu z `des_jax.py` na układ wierszowy

`des_jax.py` (i R) trzyma populację jako **kolumny**: `population.shape == (N, λ)`.
W `pydes` populacja jest **wierszowa**, jak w pycma: `population.shape == (λ, N)`,
jeden wiersz = jeden osobnik.

Zasada ogólna: oś osobników przechodzi z `axis=1` na `axis=0`, oś współrzędnych
z `axis=0` na `axis=1`, a wektory `(N,)` (granice, średnie) broadcastują się same,
więc znikają wszystkie `[:, None]`.

## Kształty buforów

| Bufor | `des_jax.py` | `pydes` |
|---|---|---|
| `population`, `population_repaired` | `(N, λ)` | `(λ, N)` |
| `diffs` | `(N, λ)` | `(λ, N)` |
| `history` | `(hist_size, N, μ)` | `(hist_size, μ, N)` |
| `d_mean` (`shift_mean_history`) | `(N, hist_size)` | `(hist_size, N)` |
| `pc` | `(N, hist_size)` | `(hist_size, N)` |
| `fitness`, `ft_history` | `(λ,)`, `(hist_size,)` | bez zmian |
| `new_mean`, `old_mean`, `cum_mean`, `pop_mean`, `best_individual` | `(N,)` | bez zmian |

## Operacje do przepisania

| Gdzie (`des_jax.py`) | `des_jax.py` `(N, λ)` | `pydes` `(λ, N)` |
|---|---|---|
| `_initial_state_fields`: losowanie populacji (R L202) | `random.uniform(..., shape=(N, lam), minval=0.8 * self.lower[:, None], maxval=0.8 * self.upper[:, None])` | `rng.uniform(0.8 * self.lower, 0.8 * self.upper, size=(lam, N))` |
| `_initial_state_fields` / `_generate`: średnia populacji (R L220, L317) | `population @ self.weights_pop` | `self.weights_pop @ population` |
| `_generate`: selekcja μ najlepszych (R L251-252) | `state.population[:, selection]` | `state.population[selection]` |
| `_generate`: średnia selekcji (R L259-260) | `selected_points @ self.weights` | `self.weights @ selected_points` |
| `_generate`: zapis `d_mean` (R L263-264) | `d_mean.at[:, head].set(...)` | `d_mean[head] = ...` |
| `_generate`: poprzedni `pc` (R L276) | `state.pc[:, head - 1]` | `state.pc[head - 1]` |
| `_generate`: zapis `pc` (R L279) | `pc.at[:, head].set(pc_entry)` | `pc[head] = pc_entry` |
| `_generate`: próbki z historii (R L290-291) | `history[history_sample, :, x1sample]` | `history[history_sample, x1sample]` (wynik i tak `(λ, N)`) |
| `_generate`: `dm`, `pcv` (R L292-294) | `d_mean[:, history_sample]`, `pc[:, history_sample2]` | `d_mean[history_sample]`, `pc[history_sample2]` |
| `_generate`: diffs (R L295-296) | `sqrt(cc) * ((x1 - x2).T + noise1[None, :] * dm) + sqrt(1 - cc) * noise2[None, :] * pcv` | `sqrt(cc) * ((x1 - x2) + noise1[:, None] * dm) + sqrt(1 - cc) * noise2[:, None] * pcv` |
| `_generate`: szum nowej populacji (R L299) | `random.normal(k7, (N, lam))` | `rng.normal(size=(lam, N))` |
| `_generate`: nowa populacja (R L299) | `new_mean[:, None] + ft * diffs + ...` | `new_mean + ft * diffs + ...` |
| `_generate`: licznik naprawionych (R L307-311) | `jnp.any(population != population_repaired, axis=0)` | `np.any(population != population_repaired, axis=1)` |
| `_process_eval`: wykrywanie naprawionych (R L129) | `jnp.all(changed, axis=0)` / `jnp.any(changed, axis=0)` | `axis=1` |
| `_process_eval`: odległość do kary (R L131) | `jnp.sum((population - population_repaired) ** 2, axis=0)` | `np.sum(..., axis=1)` |
| `_process_eval`: najlepszy osobnik (R L330-332) | `state.population[:, wb]`, `state.population_repaired[:, wb]` | `state.population[wb]`, `state.population_repaired[wb]` |
| `tell`: maska w granicach | `jnp.all((population >= lower[:, None]) & (population <= upper[:, None]), axis=0)` | `~constraint_handler._infeasible_mask(population)` |
| `_bounce_back_pop` | `jax.vmap(self.bounce_back_boundary, in_axes=1, out_axes=1)(pop)` | niepotrzebne: `ConstraintHandler.bounce_back_boundary` działa na całej populacji |

## Pułapki

- **Iloczyn macierzowy.** `P @ w` vs `w @ P`: przy N ≠ λ zła wersja rzuci błąd kształtu,
  ale przy **N == λ wykona się i da złe liczby**. Testy muszą mieć N ≠ λ.
- **`.at[...].set(...)` z JAX** w NumPy to zwykłe przypisanie w miejscu (`a[i] = v`).
  Jeśli stan ma pozostać niemutowalny, najpierw zrób `a = a.copy()`.
- **`noise[None, :]` → `noise[:, None]`.** Szum per osobnik musi się rozciągać wzdłuż osi
  współrzędnych, czyli być kolumną `(λ, 1)`.
- **Klucze PRNG.** `random.split` + `random.normal(key, ...)` zastępuje jeden
  `np.random.Generator` (`self.rng = np.random.default_rng(seed)`); kolejność losowań
  zmieni wyniki względem `des_jax.py`, więc porównania rób statystycznie, nie bit w bit.
