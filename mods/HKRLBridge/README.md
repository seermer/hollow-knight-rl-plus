# HKRLBridge

Helper mod for Hollow Knight RL runs (spec 08). A BepInEx 5 plugin for the current game build (Unity 6,
game version 1.5.12620). Roles: input injection through the game's input layer, background running, privileged
signals and events, reset automation for Hall of Gods fights, and time control. Every role is off until a client
enables it; the wire protocol is in [protocol/PROTOCOL.md](protocol/PROTOCOL.md).

## Isolation from the user's own game

RL launches must not change how the game behaves for the user, and the user's own mods must not change what
the policy sees. So:

- **Separate BepInEx tree.** The installer copies the game's BepInEx core to `<game>/HKRL/BepInEx` and puts only
  this plugin there. The launcher starts the game with Doorstop pointed at that tree
  (`--doorstop-target-assembly`), so other plugins (HP bars, damage numbers, ...) never load in RL runs, and
  normal Steam launches never load this plugin.
- **Separate saves.** The plugin redirects the save directory to `<game>/HKRL/BepInEx/hkrl_saves` before the game
  reads it, and quits the game if the redirect did not take. Copy a save there as `user1.dat` (slot 1) to use it.
- **Settings restored.** The launcher exports the game's registry settings before launch and restores them
  after exit (window size arguments and in-game changes would otherwise persist).
- **Focus.** The game window takes focus when it opens; the plugin hands focus back to the previous window
  within about a second, and the launcher moves the game window to the bottom of the z-order.

## Build and install

Needs the .NET SDK (8 or later) and BepInEx 5 installed in the game folder.

```bash
uv run python -m hollow_knight_rl_plus.envs.hk.install
```

This builds the plugin against the installed game's assemblies and lays out the isolated tree. Rerun it after a
game or BepInEx update.

## Launching

The Steam client must be running. The launcher sets the environment the Steam client gives games it starts
(`SteamAppId`), so the game does not relaunch itself through Steam and lose the Doorstop arguments; Steam still
checks ownership.
