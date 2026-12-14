import argparse
from pathlib import Path
import sys
from gguf import GGUFReader, GGUFWriter

PLE_NAME_HINTS = ("per_layer_token_embd", "engram", "ngram", "ple")
MIN_PLE_BYTES = 4 * 1024**3  # 4 GiB práh pro záložní detekci


def detect_arch(reader: GGUFReader) -> str:
  for field in reader.fields.values():
    if field.name == "general.architecture":
      raw = field.parts[field.data[0]]
      return bytes(raw).decode("utf-8", errors="replace")
  return "qwen4moe"


def find_ple_tensor(
    reader: GGUFReader, hints: tuple[str, ...] = PLE_NAME_HINTS
) -> tuple[str | None, str]:
  # 1. Přesnější shoda podle názvu
  for t in reader.tensors:
    low = t.name.lower()
    if any(hint in low for hint in hints):
      return t.name, "shoda názvu"

  # 2. Záložní detekce: největší tenzor nad prahem
  large = [t for t in reader.tensors if t.n_bytes >= MIN_PLE_BYTES]
  if large:
    large.sort(key=lambda x: x.n_bytes, reverse=True)
    return large[0].name, f"největší tenzor nad {MIN_PLE_BYTES // (1024**3)} GiB"

  return None, "nenalezeno"


def print_top_tensors(reader: GGUFReader, limit: int = 10) -> None:
  print("Největší tenzory v souboru:")
  for t in sorted(reader.tensors, key=lambda x: x.n_bytes, reverse=True)[:limit]:
    print(
        f"  {t.name:45} | {t.tensor_type.name:10} |"
        f" {t.n_bytes / 1024**3:6.2f} GB"
    )


def resolve_replacement_tensor(
    ple_reader: GGUFReader, target_name: str, explicit_name: str | None
):
  if explicit_name:
    found = next((t for t in ple_reader.tensors if t.name == explicit_name), None)
    if found is None:
      print(
          f"CHYBA: Tenzor '{explicit_name}' nebyl v PLE souboru nalezen."
      )
      print_top_tensors(ple_reader)
      sys.exit(1)
    return found, "ručně zadaný název v PLE zdroji"

  exact = next((t for t in ple_reader.tensors if t.name == target_name), None)
  if exact is not None:
    return exact, "shoda názvu s cílovým tenzorem"

  detected_name, reason = find_ple_tensor(ple_reader)
  if detected_name:
    found = next((t for t in ple_reader.tensors if t.name == detected_name), None)
    if found is not None:
      return found, f"autodetekce v PLE zdroji ({reason})"

  print("CHYBA: Ve zdrojovém PLE souboru se nepodařilo najít vhodný tenzor.")
  print_top_tensors(ple_reader)
  sys.exit(1)


def copy_metadata(reader: GGUFReader, writer: GGUFWriter) -> None:
  for field in reader.fields.values():
    if field.name.startswith("GGUF.") or field.name == "general.architecture":
      continue
    val = field.contents()
    writer.add_key_value(field.name, val, field.types[0])


def export_standalone_ple(
    arch: str,
    reader: GGUFReader,
    ple_tensor,
    export_path: Path,
) -> None:
  ple_writer = GGUFWriter(str(export_path), arch=arch)
  copy_metadata(reader, ple_writer)
  ple_writer.add_tensor(
      ple_tensor.name,
      ple_tensor.data,
      raw_shape=ple_tensor.shape,
      raw_dtype=ple_tensor.tensor_type,
  )
  ple_writer.write_header_to_file()
  ple_writer.write_kv_data_to_file()
  ple_writer.write_tensors_to_file()
  ple_writer.close()
  print(f"Exportován samostatný PLE GGUF -> {export_path}")


def confirm_action(
    actions: list[str],
    target_tensor,
    reason: str,
    dst_path: Path | None,
    export_ple_path: Path | None,
    replacement_tensor=None,
    rep_reason: str | None = None,
) -> bool:
  print("\n--- KONTROLA PŘED ZÁPISEM ---")
  print(f"Plánované akce   : {', '.join(actions)}")
  print(
      f"Cílový tenzor    : {target_tensor.name} ({target_tensor.tensor_type.name},"
      f" {target_tensor.n_bytes / 1024**3:.2f} GB) [{reason}]"
  )
  if export_ple_path is not None:
    print(f"Export PLE do    : {export_ple_path}")
  if replacement_tensor is not None:
    print(
        f"Nový PLE tenzor  : {replacement_tensor.name}"
        f" ({replacement_tensor.tensor_type.name},"
        f" {replacement_tensor.n_bytes / 1024**3:.2f} GB,"
        f" shape={tuple(replacement_tensor.shape)}) [{rep_reason}]"
    )
    if tuple(target_tensor.shape) != tuple(replacement_tensor.shape):
      print(
          "VAROVÁNÍ: Rozměry (shape) se liší:"
          f" {tuple(target_tensor.shape)} vs {tuple(replacement_tensor.shape)}!"
      )
  if dst_path is not None:
    print(f"Výstupní model   : {dst_path}")
  answer = input("Pokračovat a zapsat GGUF? [a/N]: ").strip().lower()
  return answer in ("a", "ano", "y", "yes")


def run(
    src_path: Path,
    dst_path: Path | None,
    target_name: str | None = None,
    ple_src_path: Path | None = None,
    ple_src_tensor_name: str | None = None,
    export_ple_path: Path | None = None,
    dry_run: bool = False,
    assume_yes: bool = False,
) -> None:
  if not src_path.exists():
    print(f"CHYBA: Vstupní soubor neexistuje: {src_path}")
    sys.exit(1)

  if ple_src_path is not None and not ple_src_path.exists():
    print(f"CHYBA: Zdrojový PLE soubor neexistuje: {ple_src_path}")
    sys.exit(1)

  reader = GGUFReader(str(src_path), mode="r")
  arch = detect_arch(reader)

  if target_name:
    ple_name, reason = target_name, "ručně zadáno"
  else:
    ple_name, reason = find_ple_tensor(reader)

  print(f"Vstupní soubor : {src_path}")
  print(f"Architektura   : {arch}")
  print(f"Počet tenzorů  : {len(reader.tensors)}")

  if not ple_name:
    print("\nUPOZORNĚNÍ: PLE tenzor nebyl automaticky nalezen. Zápis zrušen.")
    print_top_tensors(reader)
    sys.exit(1)

  target_tensor = next((t for t in reader.tensors if t.name == ple_name), None)
  if target_tensor is None:
    print(f"\nCHYBA: Zadaný tenzor '{ple_name}' nebyl v souboru nalezen.")
    print_top_tensors(reader)
    sys.exit(1)

  replacement_tensor = None
  rep_reason = None
  if ple_src_path is not None:
    ple_reader = GGUFReader(str(ple_src_path), mode="r")
    replacement_tensor, rep_reason = resolve_replacement_tensor(
        ple_reader, target_tensor.name, ple_src_tensor_name
    )

  actions = []
  if export_ple_path is not None:
    actions.append("EXPORT PLE")
  if dst_path is not None:
    if replacement_tensor is not None:
      actions.append(f"NAHRADIT PLE z '{ple_src_path.name}'")
    else:
      actions.append("VYŘADIT PLE")

  print(
      f"Cílový tenzor  : {target_tensor.name} "
      f"({target_tensor.tensor_type.name}, "
      f"{target_tensor.n_bytes / 1024**3:.2f} GB, "
      f"shape={tuple(target_tensor.shape)}) [{reason}]"
  )
  if replacement_tensor is not None:
    print(
        f"Náhrada z PLE  : {replacement_tensor.name} "
        f"({replacement_tensor.tensor_type.name}, "
        f"{replacement_tensor.n_bytes / 1024**3:.2f} GB, "
        f"shape={tuple(replacement_tensor.shape)}) [{rep_reason}]"
    )

  if dry_run:
    print("\nRežim --dry-run: žádné soubory nebyly zapsány ani upraveny.")
    print_top_tensors(reader, limit=6)
    return

  if not assume_yes and not confirm_action(
      actions,
      target_tensor,
      reason,
      dst_path,
      export_ple_path,
      replacement_tensor=replacement_tensor,
      rep_reason=rep_reason,
  ):
    print("Zrušeno uživatelem. Nic nebylo zapsáno.")
    sys.exit(0)

  if export_ple_path is not None:
    export_standalone_ple(arch, reader, target_tensor, export_ple_path)

  if dst_path is not None:
    writer = GGUFWriter(str(dst_path), arch=arch)
    copy_metadata(reader, writer)

    replaced = 0
    removed = 0
    kept = 0

    for tensor in reader.tensors:
      if tensor.name == target_tensor.name:
        if replacement_tensor is not None:
          print(
              f"Vkládám náhradní tenzor '{replacement_tensor.name}' "
              f"({replacement_tensor.tensor_type.name}) jako '{tensor.name}'"
          )
          writer.add_tensor(
              tensor.name,
              replacement_tensor.data,
              raw_shape=replacement_tensor.shape,
              raw_dtype=replacement_tensor.tensor_type,
          )
          replaced += 1
        else:
          print(f"Vyřazuji tenzor: {tensor.name}")
          removed += 1
        continue

      writer.add_tensor(
          tensor.name,
          tensor.data,
          raw_shape=tensor.shape,
          raw_dtype=tensor.tensor_type,
      )
      kept += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(
        f"Hotovo -> {dst_path} | zachováno: {kept}, "
        f"nahrazeno: {replaced}, vyřazeno: {removed}"
    )


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description=(
          "Export, odstranění nebo nahrazení PLE / n-gram tenzoru v GGUF"
          " souboru."
      )
  )
  parser.add_argument("src", type=Path, help="Vstupní .gguf soubor")
  parser.add_argument(
      "dst", type=Path, nargs="?", help="Výstupní .gguf soubor (volitelný při --export-ple)"
  )
  parser.add_argument(
      "--tensor",
      type=str,
      default=None,
      help="Vynutit název cílového PLE tenzoru ve vstupním souboru",
  )
  parser.add_argument(
      "--export-ple",
      type=Path,
      default=None,
      help="Exportovat nalezený PLE tenzor do samostatného .gguf souboru",
  )
  parser.add_argument(
      "--ple-src",
      type=Path,
      default=None,
      help=(
          "Volitelně: cesta k GGUF souboru s kvalitním (např. Q8_0) PLE"
          " tenzorem"
      ),
  )
  parser.add_argument(
      "--ple-src-tensor",
      type=str,
      default=None,
      help=(
          "Volitelně: přesný název tenzoru uvnitř --ple-src (jinak"
          " autodetekce)"
      ),
  )
  parser.add_argument(
      "--dry-run",
      action="store_true",
      help="Pouze ověří a vypíše kandidáty, nic nezapisuje",
  )
  parser.add_argument(
      "-y",
      "--yes",
      action="store_true",
      help="Přeskočí interaktivní potvrzení před zápisem",
  )
  return parser.parse_args()


if __name__ == "__main__":
  args = parse_args()
  if not args.dry_run and args.dst is None and args.export_ple is None:
    print(
        "CHYBA: Zadej výstupní .gguf soubor, nebo použij --export-ple /"
        " --dry-run."
    )
    sys.exit(1)
  run(
      src_path=args.src,
      dst_path=args.dst,
      target_name=args.tensor,
      ple_src_path=args.ple_src,
      ple_src_tensor_name=args.ple_src_tensor,
      export_ple_path=args.export_ple,
      dry_run=args.dry_run,
      assume_yes=args.yes,
  )
