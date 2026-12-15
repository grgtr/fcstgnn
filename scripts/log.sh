#!/bin/bash
export TZ=Europe/Moscow
name="$(date +%Y%m%d-%H%M%S-%N)"
printf '\n### %s · %s\n\n[Команда](logs/%s.sh) · [Вывод](logs/%s.log)\n\n' "$(date -Is)" "$1" "$name" "$name" >> JOURNAL.md
cat > "logs/$name.sh"
printf '    bash logs/%s.sh\n' "$name" >> JOURNAL.md
bash -eo pipefail "logs/$name.sh" 2>&1 | tee "logs/$name.log"
res=${PIPESTATUS[0]}
printf '\n%s · %s · код %s, %s с.\n' "$(date -Is)" "$1" "$res" "$SECONDS" >> JOURNAL.md
exit "$res"
