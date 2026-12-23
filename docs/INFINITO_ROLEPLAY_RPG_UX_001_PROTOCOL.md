# RPG-UX-001 — test protocol (frozen before implementation, 2026-12-23)

## Question

Can the room hold the play loop asked for (narrate, declare, roll, resolve, keep), with rolls made and kept by
the server, whatever model is the master?

## Scope of this version

1. Dice made by the server.
2. A versioned master protocol returned with the room, plus the table's own rules.
3. A structured scene (clock, dialogue, suggested actions, vitals, objectives) drawn by the page.

Not in this version: a clock and timeline per group, a knowledge ledger, experience and inventory accounting,
entity reference pictures. Sheets, private notes, maps, chat and library are reused as they are.

## Baseline

The room as deployed (PR 433): free text scene, no rolls.

## Checks (all must pass)

1. Dice: results within the die; open-ended high adds further rolls, open-ended low subtracts; modifiers and
   bands give the expected total and reading; an unmodified band (fumble) wins over a total band.
2. A roll is made once: rolling again, or asking again with the same id and turn, changes nothing.
3. No tool or page operation can edit or delete a made roll. A pending one can be cancelled.
4. A player's character is rolled only by its owner; the master cannot roll it from a tool.
5. A player sees their characters' rolls and public ones; never another's or a hidden one (view, page, status).
6. A turn with a pending roll is not resolved.
7. A bad roll request or scene frame changes nothing.
8. The master's context carries the protocol, its version, the table rules and the rolls; a player's view does
   not carry the protocol.
9. Frame text is escaped on the page; suggested actions only draft text.
10. Rooms made before this behave as before; deleting a room removes its rolls.
11. Through the tools and two browsers-like clients: request, roll on the page, resolve with a frame.
12. The existing suite stays green.

## Gate and what would change the plan

All checks pass: offer it for publication. It does not show that play feels like the reference conversation;
only Enrique playing can. If he finds the loop slow (roll on the page, then tell the master), change who
triggers resolution before adding features. No claim is made about different models or MERP correctness: the
engine knows no rules.
