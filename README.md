## Pytania

**W jaki sposób odróżniamy zadanie minimalizacji od maksymalizacji z poziomu kodu?**

**Co z populacją początkową?**

**Jaką selekcję stosujemy?**

**Co robimy z budżetem?**

**Czy potrzebujemy tego najlepszego jako osobna metoda?**

O sukcesie mówimy wtedy, kiedy potomek w populacji potomnej jest lepiej oceniony przez funkcję celu niż rodzic o odpowiadającym indeksie.

**Reguła 1/5 - Pomysł 1**
- Jeśli sukcesów jest mniej niż 1/5, to należy współczynnik F zmniejszyć, bo strzelamy na oślep
- Jeśli sukcesów jest >= 1/5, to należy współczynnik F zwiększyć, bo prawodopodobnie jesteśmy w obszarze mało zmiennym, więc chcemy eksplorować szybciej

**Nie możemy mówić o czymś takim jak Fi, bo F jest globalne dla całej populacji w rozumieniu des_jax, więc JADE odpada**.

Gdziekolwiek to F by nie było, to wzorując się na CMAES-ie, możemy jednocześnie wzorować się na jego metodzie adaptacji sigmy (u nas to będzie F), na podstawie ścieżki
ewolucji sigmy. Intuicyjnie, kiedy ścieżka jest długa, to należy to F zwiększyć, kroki są ze sobą dodatnie skorelowane i taki sam dystans moglibyśmy pokonać za pomocą
mniejszej, ale dłuższej liczby kroków. Podobnie, gdy ścieżka jest krótka, to należałoby to F zmniejszyć, bo kroki są ze sobą ujemnie skorelowane, znoszą się wzajemnie,
a my błądzimy przypadkowo. W idealnym przypadku, kiedy kroki nie są ze sobą skorelowane, to długość ścieżki jest zbliżona do normy euklidesowej rozkładu normalnego o
średniej zero i C = I - intuicyjnie kroki rzeczywiście wyglądają tak, jakbyśmy przeszukiwali przestrzeń losowo.