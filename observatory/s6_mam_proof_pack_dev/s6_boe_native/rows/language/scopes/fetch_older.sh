#!/bin/sh
set -eu
cd "$(dirname "$0")/../../.."
mkdir -p source
curl -fsSL "https://www.boe.es/diario_boe/xml.php?id=BOE-A-2025-22466" -o source/BOE-A-2025-22466.xml
