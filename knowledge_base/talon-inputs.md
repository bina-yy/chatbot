# Talon input methods and prerequisites

Source: https://talonvoice.com/docs/

## Voice commands, eye tracking and head movement

Check the user's Talon release, microphone and installed command set before recommending a voice phrase or action. Eye tracking and head movement depend on supported hardware or tracking software and on the commands or extensions installed. Verify the exact device, OS, and release against Talon's documentation before assuming pointer control is available. Avoid assuming that visual evidence of a device shows which software is running.

## Mouth sounds and facial expressions

Confirm the sound or expression events that the user's installation recognizes before proposing a binding. Some control designs require an add-on, a community script or a compatible tracker. A standalone `.talon` file cannot add a new gesture detector. Choose a trigger that is comfortable, distinct from normal movement or speech and easy to disable. A documented voice command for the same action can provide a fallback when a second input method is available.

## Design for everyday use

Map a small set of the user's most frequent actions first. Scope shortcuts to the intended app where possible and prefer reversible actions while evaluating trigger reliability. Use a more deliberate trigger or explicit confirmation for a destructive action. Keep prerequisites visible when something depends on a particular device, add-on or command set.
