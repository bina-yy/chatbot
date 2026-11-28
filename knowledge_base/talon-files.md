# Talon files and contexts

Source: https://talonvoice.com/docs/reference/guide.language.html

## Commands and actions

Talon stores custom voice commands in `.talon` files under the `user` directory inside Talon Home. A voice rule consists of words to recognize, a colon, and an action. Put a single action on the same line, or put each action on its own indented line after the trigger for a sequence. `key()` sends a keyboard shortcut and `insert()` types text. A physical key binding can also be a trigger. Consult the command reference before using special syntax.

```talon
test greeting: insert("Hello")
page forward: key(pagedown)
```

## Context and compatibility

Optional matchers above a line containing only `-` control when a Talon file applies. Examples include `app.name` and `os`. The operating-system matcher values are `windows`, `mac`, and `linux`. Verify the actual application name and shortcut on the user's platform. macOS shortcuts often use `cmd` where Windows shortcuts use `ctrl`. Lines starting with `#` are comments. A file without a context applies broadly.

## Troubleshooting

Check Talon's log for parse errors and confirm the file appears under Talon Home's `user` directory. Check whether speech recognition is active, the trigger matches the words spoken, and the current app, platform or mode satisfies the file's context. Test one reversible mapping at a time. Actions in the `user.` namespace require definitions from the user's installed scripts or community command set. Talon's scripting console can list actions using `actions.list()`.
