# INFINITO Roleplay · RP3 · Invited players without an account

The host still needs an INFINITO account: they create the room, run the master over MCP and keep the PDF
library. Their friends do not. It needs the same flag as [RP1](INFINITO_ROLEPLAY_RP1.md).

## Start a game

1. In `/memory/roleplay` choose an adventure from your library (or none) and **Crear partida**.
2. The room waits in a lobby with a public link (`https://<server>/roleplay#<code>`, 30 days). Whoever opens it
   enters without an account and makes one character: name, avatar, race, profession, characteristics, gear and
   story. Everyone sees who is there; each sheet stays with its owner and the master. The host makes theirs too.
   The link can be replaced or closed; anyone who has it can take one of the eight places.
3. **Comenzar partida** hands the host a prompt that opens in Claude or ChatGPT. The server calls no model: the
   host presses send, and the master publishes the first scene with `rp_resolve_turn` on turn 1.

The avatar is shrunk in the browser to a 192 px JPEG (at most 60 KB) and sealed with the room.

## Pictures

The host uploads a map or illustration from the room page (shrunk in the browser to fit the 256 KB request limit),
or the master calls `rp_show_image` with a page of a linked book and an optional crop. Everyone at the table sees
it; the page refreshes by itself. The newest 12 are kept, sealed with the room key in `roleplay.db`. A book page can
hold GM text: the master must crop it out, and the host can remove any picture.

## Delete a game

At the bottom of the room the host ticks the box and presses **Borrar definitivamente**. Scenes, characters, chat,
pictures, seats and book links go; the books stay. Server backups made before keep a sealed copy until they rotate
out.

## Invite a friend

1. In `/memory/roleplay`, open the room and choose **Generar invitación** next to a free character.
2. Send the link shown (`https://<server>/roleplay#<code>`). It works once, for 24 hours. The code travels
   after `#`, so the browser does not send it to the server until the friend presses **Entrar en la mesa**.
3. The friend opens their sheet in a new tab and confirms actions at `/roleplay`. They see what a guest with an account
   sees: the public scene, their own sheet, clues and actions, and who is ready. Never the library.

## Table talk

Each room has a chat for the people at the table, to agree on actions before confirming them. It is sealed
with the room, keeps the last 100 messages of up to 500 characters and passes the same secret filter. The
master tools do not return it. Someone who takes a seat later can read what is already there.

## What holds the seat

A random `rp_guest` cookie (HttpOnly, SameSite=Lax, path `/roleplay`, 180 days from the last visit). Its hash
names the seat and a key derived from it wraps the room key, so the server's files alone open nothing. There is
no recovery: a friend who clears cookies or changes device needs the host to use **Liberar puesto** and send a
new invitation. Releasing also removes anyone else's access to that seat. A confirmed action stays.

Anyone holding an unused invitation can take the seat, so send each link to one person. Without a valid code a
visitor stores nothing on the server. The limits of the RP1 pilot still apply.

## Backups

`infinito-remote backup` copies `roleplay.db` and every `roleplay-pdf.db` through SQLite. A restore brings back
rooms, turns, confirmed actions and books; invitations and public links are not copied, so the host makes new ones.
A deleted book stays, sealed, in older copies until they age out. Copies grow with the libraries.

## Vampire: The Masquerade V20

**Nueva partida** asks for the game: MERP or Vampire V20. A Vampire table only offers the adventures whose system
names Vampire, has its own character form (clan, attributes, disciplines) and counts health in levels.
`rp_roll_request` with `difficulty` rolls a d10 pool: the server counts successes, takes one away per 1, adds one
for willpower, counts 10s twice with a speciality and marks the botch. The master's protocol says so for these
tables only.

## Guided character creation

The character form offers only the manual's options and the server validates them again
(`remote_roleplay_forms.py`, `remote_roleplay_merp.py`, `remote_roleplay_v20.py`). Each change asks the server
for the most every select may hold (`limits`) and the page disables the rest, so a sheet cannot be filled past
its budgets. Vampire follows the order of the book: the points of each budget first, no Ability above 3, and the
freebies only once everything is placed. Dice are thrown by the
server, one button per throw, kept in the room and never replaced; throws that depend on a choice commit to it. MERP follows section 3 and tables BT-1..6, CGT-2..5, ST-1 and ST-4
of the English rulebook. Vampire V20 takes its budgets and trait names from the official Spanish sheet; limits,
freebie costs, clan disciplines, generation and blood follow the core book and are not checked against a copy;
the 7/5/3, 13/9/5, cap of 3 and freebie costs match the creation chapter of the Dark Ages 20th anniversary book.
Not covered: V20 merits and flaws, roads other than Humanity, and bloodlines. Sheets written by the master
through `rp_create_game` are not validated.
