# Alien Maia 3 for A.C.A.S

An unofficial player-style ONNX network based on the fork's bundled Maia 3 model. It adds a learned policy adapter and 128 opening positions. The original value head is preserved.

### Select the model

If you already have A.C.A.S, the fastest method is to select **Maia 3 → Maia 3 Weights ⚙ → Upload ONNX**. Choose **Alien-Maia3.onnx** from the extracted extension folder. The selected filename should appear in the Weights panel.

To add the button in Brave or Chrome, extract the extension ZIP once to a permanent folder. In Manage extensions enable Developer mode, select **Load unpacked** and select the folder containing manifest.json. Click the alien toolbar icon to open the A.C.A.S settings page. Choose the profile you want, select the built-in **Maia 3** engine, open **Maia 3 Weights ⚙** and click **Use Alien Maia 3**. Existing settings, including skill, continue to apply. Use the original reset control beside the upload button to switch back to stock Maia 3. Uninstalling the picker leaves A.C.A.S's separately saved profile selection intact.

The extension is an add-on for A.C.A.S. It needs the current A.C.A.S settings page with personal Maia 3 support. It reads the bundled file locally and passes it to the standard ONNX input on that page. It has no chess-site content scripts, new board handling, move execution, timing logic or anti-detection features. Use only where engine assistance is permitted. The model approximates a repertoire, and cannot guarantee a rating or a specific player's decisions.

### Build and verify

With Node.js 22.15+ in the [fork](https://github.com/UndoneMajor/A.C.A.S), run these commands from the repository root.

```sh
node tools/alien-package.mjs Alien-Maia3
node tools/alien-check.mjs Alien-Maia3/Alien-Maia3.onnx
```

The compressed adapter and opening tensors are in `tools/alien-weights.gz`. The builder combines them with the existing Maia network using the repository's DoppelMaia exporter. It verifies that the output matches the tested 94,583,226-byte file. SHA-256 is `9a0fcaf93152c50564822d9a8b1b43d33ff1517644e2f68d878505d94d8598ab`.

For an optional fresh fit using the [public February 2025 PGN](https://api.chess.com/pub/player/witty_alien/games/2025/02/pgn), run `node tools/alien-maia.mjs february-2025.pgn results`. The raw games are not distributed. This derives a 64-feature adapter with six training passes and a 128-position opening table. White's signature Caro-Kann line is explicitly emphasized through 7.Nf3. Other positions use the learned policy correction. The model uses Maia's side-to-move coordinates and the host filters legal moves.

### Scope of the evidence

From 2,150 public records, 1,872 games from February 1–24 provided 50,588 player moves for repertoire counts and sample selection. Nine empty records were dropped. The gradient fit used 3,380 examples, with repeated openings capped. The held-out set used February 25–28, with 269 games. It includes themed starting positions. For each game that reached the relevant turn, one prediction was scored on the player's sixth and sixteenth moves. At model settings 2200 for both sides the top-choice comparisons were as follows.

| Player turn | Stock Maia 3 | Alien Maia 3 |
| --- | ---: | ---: |
| Move 6 | 195 / 268 | 197 / 268 |
| Move 16 | 131 / 226 | 132 / 226 |
| Combined | 326 / 494 | 329 / 494 |

The combined difference is small and may reflect sampling variation. These figures are from the fitted adapter and repertoire at export, not a win-rate estimate. The complete exported model was also run through the A.C.A.S ONNX runtime for 14 positions at each of five skill settings. Both 3.Nd2 and 3.Nc3 routes gave 6.Nxf7 after the standard continuation.

Based on [A.C.A.S](https://github.com/Psyyke/A.C.A.S), [Maia 3](https://github.com/CSSLab/maia3) and the fork's DoppelMaia exporter. See the original license and notices. No affiliation with Witty Alien or endorsement by the player is implied.
