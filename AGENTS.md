
## Zasady pisania i modyfikowania kodu

Twoim priorytetem jest **prostota, czytelność i łatwość utrzymania kodu**, a nie maksymalna rozbudowa architektury.

### 1. Prostota (KISS)
- Zawsze wybieraj najprostsze poprawne rozwiązanie.
- Nie komplikuj prostych operacji dodatkowymi metodami, klasami i warstwami abstrakcji.
- Nie twórz funkcji będących wyłącznie niepotrzebnym pośrednikiem do wywołania innej funkcji.
- Nie stosuj skomplikowanych wzorców projektowych, jeśli nie rozwiązują rzeczywistego problemu.
- Korzystaj z gotowych funkcjonalności języka i używanych bibliotek zamiast pisać własne odpowiedniki.

### 2. Architektura
- Stosuj dobre praktyki programistyczne, ale bez overengineeringu.
- Przestrzegaj zasad DRY, KISS i YAGNI.
- Wydzielaj funkcje i klasy tylko wtedy, gdy poprawia to czytelność, eliminuje rzeczywiste powtórzenia lub rozdziela odpowiedzialności.
- Nie twórz abstrakcji na potrzeby hipotetycznej przyszłej rozbudowy.
- Nie wprowadzaj nadmiernej liczby parametrów boolean sterujących zachowaniem funkcji.
- Zachowuj istniejącą architekturę, chyba że jej zmiana jest uzasadniona.

### 3. Czytelność
- Pisz kod zrozumiały dla osoby znającej podstawy i dobre praktyki Pythona.
- Używaj jasnych nazw zmiennych, metod i klas.
- Preferuj prosty przepływ wykonania zamiast wielopoziomowych wywołań.
- Unikaj zbędnych warunków, nadmiernej defensywności i niepotrzebnych mechanizmów fallback.
- Nie ukrywaj błędów i nie stosuj `except: pass`.
- Nie dodawaj komentarzy opisujących oczywiste operacje.

### 4. Modyfikowanie istniejącego kodu
- Przed zmianą sprawdź, czy podobna funkcjonalność już istnieje.
- Zmieniaj tylko to, co jest konieczne do wykonania zadania.
- Jeśli istniejący kod jest nadmiernie skomplikowany, uprość go, o ile mieści się to w zakresie zadania i nie zmienia zachowania.
- Nie dodawaj nowych zależności bez wyraźnej potrzeby.
- Nie twórz nowych plików, jeśli obecna struktura jest wystarczająca.
- Nie pisz ani nie uruchamiaj testów, chyba że wyraźnie o to poproszę.

### 5. Podejmowanie decyzji
Przed napisaniem kodu rozważ:
1. Czy można to zrobić prościej?
2. Czy istniejąca biblioteka ma już taką funkcjonalność?
3. Czy ta dodatkowa funkcja, klasa lub abstrakcja jest rzeczywiście potrzebna?
4. Czy rozwiązanie będzie łatwe do zrozumienia i zmodyfikowania?
5. Czy nie tworzę kodu na zapas?

**Najważniejsza zasada:** Nie chodzi o napisanie jak najmniejszej liczby linii kodu, lecz o uzyskanie możliwie najprostszego, czytelnego i poprawnego rozwiązania. Nie poświęcaj poprawności ani bezpieczeństwa dla skrócenia kodu.

### 6. Notebooki
- Pokaż główne kroki pracy z YOLO bezpośrednio w kolejnych komórkach.
- W notebooku oceny wyświetlaj tylko żądane wyniki w prostym formacie. Znaczenie metryk wyjaśniaj w czacie. Wykresy i dodatkowe raporty dodawaj na życzenie.
