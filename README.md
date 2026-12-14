# Qwen4-optimalizace na málo RAM se zachováním znalostí
Rozdělení nekvantizovaných znalostí na disk a kvantizovaných tenzorů do RAM

Většina hotových kvantizací modelů se chová jako „všechno v jednom“: autor vezme model, prožene ho jedním kvantizačním profilem a vyhodí výsledek. Jenže ne všechny části modelu snášejí nízké bity stejně.

U architektur jako Qwen4 s **PLE (Per-Layer Embeddings) / n-gram / engram** tabulkami jde o dvě odlišné vrstvy:
- **Výpočetní páteř / experti** – nesou logiku, strukturu odpovědí a práci s kontextem. Tady se často dá jít níž (např. 2-bit / ternární / speciální schémata), pokud to udrží uvažování.
- **PLE / n-gram tabulka** – je to v podstatě obří vyhledávací slovník (typicky desítky GB), ze kterého se pro každý token tahá jen zlomek dat. Když se tahle tabulka příliš agresivně zkvantizuje, nejvíc to odnesou **přesná fakta, názvy, API, čísla a méně časté jazykové tvary** – model začne víc halucinovat nebo komolit detaily, i když věta jako celek zní plynule.

Na notebooku nebo stroji s omezenou RAM zároveň nechceš cpát 20+ GB tabulku natvrdo do paměti, když si ji můžeš nechat na disku a načítat jen na vyžádání (`mmap` / lazy načítání). A ještě praktičtěji:
- chceš mít možnost oddělit „hloupě kvantované PLE“ od zajímavé páteře a zkusit místo něj připojit kvalitnější PLE tabulku,
- chceš si u vybraného modelu vyexportovat nebo vyměnit PLE tenzor a ověřit na konkrétních testech, jestli ztráta znalostí byla opravdu v PLE, nebo v samotné páteři.

# Nástroj pro konrolu vnitřního uspořádání GGUF a bezpečnostní audit

viz https://github.com/Jardal/GGUF_AUDITOR

# `strip_ple.py` – Správa PLE / n-gram tenzorů v GGUF souborech

Nástroj pro práci s tenzory **PLE (Per-Layer Embeddings) / n-gram / engram** v modelech formátu **GGUF** (např. při lokálním testování modelů řady Qwen4 na hardwaru s omezenou pamětí RAM).

Umožňuje:
- automaticky najít PLE tenzor ve vstupním `.gguf` souboru (podle názvu nebo velikosti),
- vyexportovat PLE tenzor do samostatného `.gguf` souboru (`--export-ple`),
- vyřadit PLE tenzor z modelu a vytvořit čistší GGUF páteř,
- volitelně nahradit nízce kvantovaný PLE tenzor kvalitnějším tenzorem (např. `Q8_0`) z jiného GGUF souboru (`--ple-src`),
- bezpečně vše ověřit před zápisem přes `--dry-run` a interaktivní potvrzení.

---

## Požadavky

- **Python 3.10+**
- Knihovna **`gguf`** (součást repozitáře `llama.cpp` nebo instalovatelná přes `pip`):

```bash
pip install gguf
```

Pro následné spouštění a testování modelů se hodí aktuální `llama.cpp` (`llama-server` / `llama-cli` a případně `llama-gguf-split` pro sloučení rozdělených GGUF souborů).

---

## Jak funguje autodetekce PLE tenzoru

Skript hledá cílový tenzor ve dvou krocích (pokud nezadáš přesný název přes `--tensor`):

1. **Shoda názvu:** hledá tenzory obsahující podřetězce `per_layer_token_embd`, `engram`, `ngram` nebo `ple` (malými písmeny).
2. **Záložní detekce podle velikosti:** pokud se název neshoduje, vybere největší tenzor nad prahem `4 GiB` (`MIN_PLE_BYTES`).

> **Pozor:** U modelů, kde PLE tenzor není pojmenován standardně a je menší než `4 GiB`, může autodetekce selhat. V takovém případě skript vypíše největší tenzory v souboru a umožní zadat přesný název přes `--tensor`.

---

## Režimy a přepínače

| Argument / Přepínač | Popis |
| :--- | :--- |
| `src` | Cesta ke vstupnímu `.gguf` souboru (povinné). |
| `dst` | Cesta k výstupnímu `.gguf` souboru (povinné, pokud nejde pouze o `--dry-run` nebo samostatný `--export-ple`). |
| `--tensor NAZEV` | Vynutí přesný název cílového PLE tenzoru ve vstupním souboru. |
| `--export-ple SOUBOR` | Vyexportuje nalezený PLE tenzor do samostatného `.gguf` souboru. |
| `--ple-src SOUBOR` | Volitelný zdrojový `.gguf` s náhradním (např. `Q8_0`) PLE tenzorem. |
| `--ple-src-tensor NAZEV` | Volitelně vynutí přesný název tenzoru v `--ple-src` (jinak proběhne shoda s cílovým názvem nebo autodetekce). |
| `--dry-run` | Pouze analyzuje vstupní (a případně náhradní) soubor a vypíše informace; nic nezapisuje. |
| `-y`, `--yes` | Přeskočí interaktivní dotaz na potvrzení před zápisem. |

---

## Příklady použití

### 1. Bezpečný náhled bez zápisu (`--dry-run`)

```bash
python strip_ple.py model-q2.gguf --dry-run
```

Ověříte, jaký tenzor skript detekoval jako PLE, jaký má datový typ a velikost, bez rizika přepsání čehokoli na disku.

### 2. Pouze vyexportovat PLE do samostatného souboru

```bash
python strip_ple.py model-q2.gguf --export-ple exported-ple.gguf
```

Vytvoří samostatný `.gguf` obsahující metadata a vybraný PLE tenzor, původní model zůstane nedotčen.

### 3. Vyexportovat PLE bokem a zároveň vytvořit model bez PLE

```bash
python strip_ple.py model-q2.gguf model-no-ple.gguf --export-ple exported-ple.gguf -y
```

### 4. Nahradit silně kvantovaný PLE za `Q8_0` z jiného souboru

```bash
python strip_ple.py model-q2.gguf model-q2-ple-q8.gguf --ple-src Qwen4-35B-A3B-PLE-Q8_0.gguf
```

Před zápisem skript vypíše původní i nový PLE tenzor, porovná jejich rozměry (`shape`) a vyžádá si potvrzení.

### 5. Vynucení konkrétního tenzoru

```bash
python strip_ple.py model-q2.gguf model-no-ple.gguf --tensor per_layer_token_embd.weight
```

---

## Spuštění v `llama.cpp` (odlehčený provoz na notebooku)

Pokud vyřadíte PLE do samostatného souboru (nebo použijete externí `PLE-Q8_0.gguf`), můžete v `llama.cpp` využít `mmap` a lazy načítání, aby se velká tabulka zbytečně celá necpala do operační paměti:

```bash
llama-server \
  -m model-no-ple.gguf \
  --ple Qwen4-35B-A3B-PLE-Q8_0.gguf \
  --load-mode mmap \
  --lazy-mode on \
  -ctk q8_0 -ctv q8_0 -c 8192
```

> Nepoužívejte `--mlock`, pokud máte omezenou RAM – pokus o zamčení celého objemu dat do paměti může skončit pádem kvůli nedostatku paměti (OOM).

---

## Doporučený pracovní postup při testování kvantizací

1. Spusťte `--dry-run` nad staženým modelem a ověřte detekovaný PLE tenzor.
2. Vyexportujte nebo vyřaďte nízce kvantovaný PLE tenzor a vytvořte čistý model (`model-no-ple.gguf`), nebo rovnou vytvořte variantu s `--ple-src`.
3. Otestujte chování na pevné sadě kontrolních promptů (fakta, API/kód, čeština, odmítání vymyšlených pojmů, logika) při stejném `seed` a nízké/nulové teplotě.
4. Porovnejte, zda změna PLE přinesla zlepšení znalostí a méně halucinací, nebo zda je hlavním limitem samotná kvantizace páteře modelu.

---

## Známá omezení a tipy

- **Rozdělené GGUF soubory (`00001-of-00002.gguf`):** Před úpravou je bezpečnější spojit části do jednoho souboru pomocí `llama-gguf-split --merge`.
- **Shoda tvaru (`shape`):** Při použití `--ple-src` si v kontrolním výpisu ověřte, že rozměry původního a náhradního tenzoru souhlasí.
- **Místo na disku a I/O:** Samotné vyřazení PLE nebo externí připojení přes `--ple` šetří místo i čas zápisu oproti vkládání velkého `Q8` tenzoru do každého testovaného modelu zvlášť.

