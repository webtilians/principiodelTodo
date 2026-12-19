#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p source
for id in BOE-B-2026-25211 BOE-A-2025-20839 BOE-A-2026-26129 BOE-B-2026-13660 BOE-A-2026-26112 BOE-A-2026-14877 BOE-A-2025-9803 BOE-A-2024-4499; do
  curl -fsSL "https://www.boe.es/diario_boe/xml.php?id=$id" -o "source/$id.xml"
done
