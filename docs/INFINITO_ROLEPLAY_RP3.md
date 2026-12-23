# INFINITO Roleplay · RP3 · Invited players without an account

The host still needs an INFINITO account: they create the room, run the master over MCP and keep the PDF
library. Their friends do not. It needs the same flag as [RP1](INFINITO_ROLEPLAY_RP1.md).

## Invite a friend

1. In `/memory/roleplay`, open the room and choose **Generar invitación** next to a free character.
2. Send the link shown (`https://<server>/roleplay#<code>`). It works once, for 24 hours. The code travels
   after `#`, so the browser does not send it to the server until the friend presses **Entrar en la mesa**.
3. The friend edits their sheet and confirms actions at `/roleplay`. They see what a guest with an account
   sees: the public scene, their own sheet, clues and actions, and who is ready. Never the library.

## What holds the seat

A random `rp_guest` cookie (HttpOnly, SameSite=Lax, path `/roleplay`, 180 days from the last visit). Its hash
names the seat and a key derived from it wraps the room key, so the server's files alone open nothing. There is
no recovery: a friend who clears cookies or changes device needs the host to use **Liberar puesto** and send a
new invitation. Releasing also removes anyone else's access to that seat. A confirmed action stays.

Anyone holding an unused invitation can take the seat, so send each link to one person. Without a valid code a
visitor stores nothing on the server. The limits of the RP1 pilot still apply, including no backup of rooms.
