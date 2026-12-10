# tdb-tweak

Hand-tune the parameters of a CALPHAD TDB file (especially ESPEI's `VV0000…` symbols) against a phase diagram that
pycalphad maps again after each change, with literature images and ESPEI ZPF data drawn over it.

## Install

Needs Python 3.11 or newer (3.12 tested). Download or clone the repository, then double-click the launcher for your
system:

| System | Launcher |
|---|---|
| Windows | `tdb-tweak.bat` |
| macOS | `tdb-tweak.command` |
| Linux | `tdb-tweak.sh` (`./tdb-tweak.sh --desktop` adds a menu entry) |

The first run creates a private environment (`.venv`) next to the launcher and installs everything, which takes a
few minutes and needs internet. Later runs start the program directly. `--update` pulls the latest version first
(for a git clone) and `--reinstall` repeats the installation. On Windows the program runs without a console window.
Errors are written to `tdb-tweak.log`; Help ▸ Open Log Folder opens its folder. Help ▸ Keyboard Shortcuts (F1) lists
every key and mouse gesture. Help ▸ About shows the version, git commit and folder that is running.

**Cloning or pulling from Cygwin, running on Windows.** Cygwin writes Unix-style permissions onto the files it
creates, which can keep Windows programs from reading them. `tdb-tweak.bat` therefore gives the program's own files
(not `.venv` or `.git`) the normal permissions of their folder again at every start, and sets `core.fileMode = false`
in the clone (as Git for Windows does), so the reset does not show up as local changes that block the next pull. To
stop Cygwin writing these permissions anywhere, mount the drives with `noacl` in Cygwin's `/etc/fstab`:
`none /cygdrive cygdrive binary,noacl,posix=0,user 0 0` (then restart every Cygwin window).

By hand:

```bash
git clone https://github.com/Zhyrek/tdb-tweak.git
cd tdb-tweak
python3 -m venv .venv
.venv/bin/pip install -e ".[test]"         # Windows: .venv\Scripts\pip install -e ".[test]"
.venv/bin/tdb-tweak examples/Cu-Mg/Cu-Mg-mcmc.tdb    # or: .venv/bin/python -m tdb_tweak
```

Optional column-generation solver (needs a C++ compiler):
`.venv/bin/pip install -e ".[cg]"`, which installs [pycalphad-cg](https://github.com/Zhyrek/pycalphad-cg) from GitHub.

Run the tests with `.venv/bin/python -m pytest`.

## Window

The window fits a 1920×1080 screen with both side panels; it opens sized to the screen. On a smaller screen, hide a
side panel with Window ▸ Parameters (Ctrl+1) or Window ▸ Overlays (Ctrl+2), or drag it out to float. Panels can
also be closed with their × and brought back from the Window menu.

* **Parameters (left).** Three columns: symbol, meaning, value.
  * **Meaning.** Phase, parameter and constituents, then the coefficient letter of
    `a + b·T + c·T·ln T + d·T² + e·T³ + f·T⁻¹`. For example, `LIQUID, L1(CU,MG), b` or `CUMG2, G(CU:MG), a`.
    Parameters with several temperature ranges show the range.
  * **Editing.** Double-click a value or start typing, then press Enter. Ctrl+Z / Ctrl+Shift+Z undo and redo.
    Changed values are bold.
  * **Keyboard tweaking.** ↑/↓ moves between parameters. Alt+↑/↓ changes the selected value by one step: 100 J/mol
    for a, 0.1 J/mol/K for b, and the equivalent for c–f. Alt+Shift+↑/↓ changes it by ten steps. Consecutive nudges of
    one value are a single undo step. The diagram redraws about 0.35 s after the last key, using a fast (warm-start)
    map.
  * **Checkpoint and ghost.** Edit ▸ Save Checkpoint (Ctrl+K) records the current parameters. The diagram of the
    checkpoint is drawn faintly in grey behind the current one, so you can see what your changes moved. When a file
    is opened, the checkpoint is its own values. Ctrl+Shift+K reverts to the checkpoint and Ctrl+G shows or hides
    the ghost. With ZPF data loaded, the status line also shows the checkpoint's ZPF score.
  * **Shared VV symbols.** A VV symbol used in several places gets one row per use, and editing any of them edits
    all of them. A parameter with two VV terms has two rows.
  * **Sorting.** By VV number; by phase → term (G, L0, L1, …, TC, BMAGN) → a, b, c…; or by phase → constituents →
    term.
  * **Elements…** picks the subsystem to edit, for example Fe-Ni-Cr of a Fe-Ni-Co-Cr database. Parameters with any
    other element are left out.
  * **Reference column:** while comparing with another TDB (File ▸ Compare With TDB…), a fourth column shows that
    file's value for each row, orange where it differs. Rows are matched by phase, parameter, constituents,
    temperature range and coefficient, so different VV numbering doesn't matter. Right-click ▸ "Use the reference
    value" copies it (one undo step).
  * **Lower-order parameters** are unaries and binaries in a ternary set. They are red, because changing one also
    changes every subsystem that contains it. A toggle hides them.
  * **Non-VV coefficients** shows the plain numbers in PARAMETER expressions so they can be edited too.
  * **History** tab: every change in order, including nudges, optimizer runs, live drags and ESPEI polishes. Click a
    step to go back or forward to it.
  * **Locks.** Right-click rows ▸ Lock (or Ctrl+L) to stop a value from being edited, nudged or varied by the
    optimizer; locked rows show 🔒 and are grey. "Lock every <phase> parameter" locks a whole phase. Locks are shared
    with the optimizer's phase tick boxes and saved in the project.
* **Diagram (centre).** The diagram types are binary T–x, ternary isothermal section and isopleth (constant x(C)).
  * **Redraw** (F5 or Ctrl+R) maps again. The mapping runs in the background, lines appear as they are traced, and
    Esc cancels. Diagram ▸ Redraw on Commit maps again after every Enter in the table.
  * **Fast redraws.** Redraws after nudges and commits start from the previous map's starting points instead of
    searching the axis edges again: about 40 % faster on Cu-Mg and 55 % on the Al-Cr-Ni section. The status line marks
    them "(fast)". A brand-new phase region that touches none of the old starting points could be missed, so F5
    always maps in full.
  * **Pointer read-out:** on a ternary section the toolbar shows the composition under the pointer (e.g. "Al 40.0,
    Cr 25.0, Ni 35.0 at.%", in the chosen unit) instead of plot coordinates.
  * **Right-click** on the diagram:
    * **Equilibrium here:** the phases at that point with the current parameters, with their fractions and
      compositions, and below them every phase that is not stable there: how many J/mol it lies above the
      equilibrium's tangent plane at its closest composition (so how much it would have to come down to appear).
    * **G–x curve:** binaries. A window with every phase's Gibbs energy across composition at that temperature,
      relative to the line between the pure elements so the differences are visible. Common tangents of the
      equilibrium are dashed, and line compounds are points.
    * **Step plot:** phase fractions vs temperature at that composition.
    * **Export figure…:** PNG, PDF or SVG. The G–x and step windows have the same entry in their own right-click
      menu.
    The G–x and step windows follow your edits: they recompute 0.3 s after a change.
  * **Diagram ▸ Check for Artifacts** scans the current system for typical CALPHAD breakages:
    * a solid stable at 4000–6000 K. An element still solid on its own there (graphite melts near 4800 K) is
      expected: its own solid near its corner is not counted, and a note says so. Every other solid still is. A gas
      phase counts as fluid, not as a solid. The checks stop at 6000 K, the usual upper limit of SGTE-style data;
      beyond it pycalphad only extrapolates the last temperature range;
    * a liquid miscibility gap at those temperatures;
    * a phase that on its own has a miscibility gap at 3000 or 5000 K (an inverted gap);
    * the liquid stable at 300 K, reported as a note;
    * **a negative heat capacity** of a phase at fixed constitution (each endmember and the equal mixture), from
      300 K up to the highest check temperature: Cp = −T·d²G/dT², typically from a T·ln T, T², T³ or 1/T term;
    * **a jump in G or dG/dT where two temperature ranges of an edited parameter meet** (a coefficient changed in
      one range but not the next; tiny jumps already in the file are not reported);
    * **parameters beyond their usual range per atom of the formula unit**, so that a 30-atom phase may carry a
      300 kJ/mol term: a 400 kJ/mol, b 100 J/mol/K, c 20, d 0.05, e 1e-5, f 1e7 per atom. The optimizer also
      rejects steps that push a parameter past its range.
    A ternary scan covers the inside of the triangle and its three binary edges. The scan also runs automatically
    after every optimization, and the optimizer rejects steps that create a new artifact.
  * **Diagram ▸ Invariant Reactions…** lists the invariant reactions and congruent points of the current map,
    hottest first: type, reaction on cooling, temperature and every phase's composition (in the display units).
    * **Binary three-phase reactions** are classified from the map itself: the boundary lines of the two outer
      phases start at the reaction and run either up (peritectic-type: they react to form the middle phase) or down
      (eutectic-type: the middle phase decomposes). Where the map does not tell, equilibria just above and below the
      reaction decide. The liquids among the phases then name it: eutectic, monotectic, eutectoid, metatectic,
      peritectic, syntectic or peritectoid. Congruent points are congruent melting or a congruent transformation.
    * **On a ternary isothermal section** the three-phase fields are listed with their corner compositions.
    * **ΔT column** (binaries): with the checkpoint ghost or a comparison TDB shown, each reaction's temperature
      minus the same reaction's there.
    * **Copy (tab-separated)** pastes into a spreadsheet; **Copy as Markdown** into notes. A reaction found more than
      once by the mapper is listed once.
  * **pdens** is the sampling density of mapping's global-minimum check, which takes most of the mapping
    time. Lowering it is faster but can miss phases.
  * **Solver:** pycalphad's solver, column generation (pycalphad-cg), or **auto**, the default when pycalphad-cg is
    installed. Auto times both solvers on the first map of a diagram and every 30 maps after, and uses the faster.
    On Cu-Mg it chose column generation (0.63 s vs 0.78 s).
* **Views bar (under the diagram controls).** A row of buttons, one per saved diagram, for the diagrams you keep
  coming back to (e.g. a zoomed binary region, the 1273 K and 1473 K sections, an isopleth), as opposed to a
  temperature you just want a quick look at.
  * **+ Save view** stores the current diagram as a button: type, elements, map ranges, section temperature or fixed
    x(C), units, solver, global-min pdens and tie-lines, plus the zoomed region if you zoomed with the toolbar. The
    suggested name can be edited.
  * **Switching:** click a button or press Ctrl+1…9. The active view is highlighted until you change the diagram
    settings.
  * **Right-click** a button to update it to the current diagram and zoom, rename it, move it, or delete it.
  * **Map all views** maps every saved view with the current values, one after another in the background, the active
    one first. Views not mapped with the current values are italic.
  * **Result cache:** every finished map is kept, keyed by its settings and the exact parameter values. Switching to
    an up-to-date view, or pressing F5 with nothing changed, shows it instantly. After an edit, the view's previous
    map stays on screen until the new one arrives.
  * The phase selection (Phases…) is shared by all views.
  * Views are saved in the project file.
* **Overlays (right).**
  * **Literature images.** Add an image, then calibrate it: diagram type, elements, units (K/°C/°F, at.%/wt.%/
    fractions) and the axis bounds to show.
    * Binary and isopleth images: click two points on each axis with known values. They do not have to be the
      corners or round numbers.
    * Any image: click N points with both values known. 3 points give an affine fit; 4 or more with "perspective"
      give a homography.
    * Partial triangles and composition windows work.
    * A magenta grid drawn back onto the image shows whether the calibration fits.
    * **Frame detection:** for binary and isopleth images, the plot frame is found automatically, even when the
      image is slightly rotated or sheared. The four axis points are placed on its corners, with the axis bounds as
      their values, so you only check them. Markers can be dragged, and "Detect frame" runs the detection again.
    * **Units in the dialog.** A new image's bounds start as the diagram's ranges, in the diagram's units. Choosing
      the image's units converts them (and the axis-point values), so a 300–2000 K image on a °C diagram starts at
      300–2000 K. Once you type a value, a unit change only relabels the values, because typed values are read off
      the image. Axis points that sit on a bound follow it when you edit the bound.
    * Calibrations are saved next to the image as `*.tdbtweak.json` and in the project.
    * Checking an image switches the diagram to its type and elements. Images are drawn in the diagram's units:
      a K image sits correctly on a °C or °F diagram, and an at.% image on a mole-fraction one. Only at.% vs wt.%
      cannot be converted, so checking a wt.% image switches the diagram to wt.% (and back for an at.% one).
      **Fit to image** (plot toolbar, or Diagram ▸ Fit Ranges to Image) maps only the window the image shows, which
      is faster.
    * **Ternary images belong to one isothermal section.** An image added while a section is shown is drawn on that
      section only (its temperature is in the calibration dialog; empty means every section). Checking it switches to
      its section, and images of other diagrams or sections are greyed in the list.
    * **A/B comparison** (button on the plot toolbar, or Diagram ▸ Compare With Image, Ctrl+B): both → literature
      image only → computed diagram only. It reuses the drawn figure and keeps a bitmap of each mode, so after the
      first round a switch takes about a millisecond; nothing is mapped again. A new map, zoom or edit starts over.
  * **Data tab.** ZPF and thermochemical datasets, loaded as files or a folder.
    * **Weights:** right-click datasets ▸ Weight (×0, ×0.25 … ×10, other). As in ESPEI, a weight divides the
      dataset's uncertainty (σ / weight). The file's own `weight` is the default, and the list shows changed weights,
      e.g. "×0.5 (file ×1)". Weights act in the optimiser's data fits, in the thermochemical score (which is in σ),
      in ESPEI MCMC polish (passed as changed copies of the data files), and in exported marked points. The ZPF
      score stays a physical RMS driving force in J/mol, so weights other than 0 don't change it; ×0 leaves a
      dataset out of every score and fit. Weights are saved in the project.
  * **ZPF data.** Points are coloured by phase. Points are coloured by phase, and tie-lines are dashed.
    * For ternaries, only tie-lines within ±5 K of the section are shown; the tolerance is adjustable.
    * The list of temperatures found in the data maps that section on double-click. Clicking a data point shows its
      reference and enables "Map section at picked point's T".
    * **ZPF score:** after each map, the status line shows how far the data are from equilibrium with the current
      parameters, e.g. "ZPF 699 J/mol (530 pts)". This follows ESPEI's approach:
      * the target hyperplane is the mean chemical potential of the single-phase equilibria at a tie-line's measured
        vertices;
      * each vertex's driving force is its phase's distance from that hyperplane;
      * the score is the RMS in J/mol, where 0 is a perfect fit.
      Each dataset in the list shows its own score, and the status-line tooltip lists the worst points.
    * **Misfit outlines:** each data point's fill is its phase colour, and its outline shows its tie-line's largest
      driving force with the current parameters: green when it fits, red from 1000 J/mol (ESPEI's ZPF uncertainty),
      and thicker the worse it is. The tie-line's value is used because its misfit often sits on a vertex that isn't
      drawn: in a liquidus dataset, the solid whose composition is unknown.
  * **Thermochemical data:** loading a datasets folder also loads ESPEI's non-ZPF data, scored the way ESPEI does.
    * **Fixed-configuration HM/SM/CPM `_MIX` and `_FORM`:** `_FORM` values are relative to the SER reference states.
    * **Activities with a reference state:** compared as chemical potentials.
    * **Excluded model contributions** come from the dataset or from its tags, as defined in an ESPEI input YAML
      found next to or above the data folder.
    * **The score** is the RMS of (model − data) / ESPEI's standard deviation, shown as e.g. "thermo 5.1σ (76 pts)"
      next to the ZPF score, with each dataset's own value in the list. On the Cu-Mg tutorial data it equals ESPEI's
      own residuals (5.14σ over 76 points).
    * **Not yet supported:** equilibrium-property data (counted as skipped).
    * **Plot:** right-click on a binary ▸ "Mixing enthalpy and data at T" opens a window with HM_MIX (or any other
      `_MIX`/`_FORM` property in the data) of each phase across the system at that temperature, with the data points.
      A thin line joins each point to the model at that point's own configuration and temperature: that difference
      is what the score counts. It follows your edits.
* **Optimize (binary invariants and congruent points, ternary tie triangles, forced reactions).** Moves a three-phase invariant (eutectic, peritectic, …)
  to a target temperature and/or target compositions of its three phases, or a congruent point (congruent melting
  or a congruent solid-state transformation) to a target temperature and composition, by adjusting the parameters
  you choose.
  * **Congruent points** are found on every binary map and marked ◇. The marker is the exact point, solved from
    equal chemical potentials of both elements in the two phases at one composition; that is accurate to about
    1 mK and takes a few ms. Right-click one and choose "Optimize congruent point…", then drag the point. If one
    phase is a line compound (e.g. CuMg₂), the composition is fixed at its stoichiometry and only T can be dragged
    or targeted.
  * **Targets:** right-click close to an invariant line or a congruent point and choose "Optimize…". The point is
    added to the target list in the Optimize tab; the "On this map" list can add points too. Every target is drawn
    with numbered handles:
    * invariant: drag the dashed line up or down for T, and each end point sideways for that phase's composition;
    * congruent point: drag the point.
    The Want column shows the same values and can be typed into; tick boxes leave single values out.
  * **Ternary tie triangles:** on an isothermal section, right-click inside (or near) a three-phase triangle and
    choose "Optimize tie triangle…", then drag its corners. The target is the composition of each corner; T is the
    section's. At fixed T and P the three corners have no freedom left, so each one is solved directly (pycalphad's
    solver with the overall composition inside the triangle). A target stays on its own section: on another
    section it is not drawn, and it is never matched to a triangle of the same phases there.
  * **Forced tie triangles:** right-click a section ▸ "Force a tie triangle here…" and choose three phases (the
    phases of the nearest boundaries are suggested; a phase chosen twice is two composition sets, e.g. B2 + B2#2).
    The triangle does not have to exist on the map: its three-phase equilibrium is solved from the corners as a
    metastable state, and besides the corner targets it gets one more residual: how much more stable than its tie
    plane the most stable other phase is (each phase sampled, the best samples relaxed at the triangle's chemical
    potentials with pycalphad's DormantPhase; the triangle's own phases count away from their own corners). The
    target is met when the corners are in place and no other phase lies below the plane. Drawn dash-dotted.
    Example (Al-Cr-Ni, 1273 K): with BCC_A2 L0(Al,Cr) changed from −54900 to −40000 the B2 + B2#2 + liquid
    triangle gives way to B2 + L12 + liquid; forcing it back with four parameters returns L0 to −54057 and the
    triangle to the map in two iterations.
  * **Forced reactions:** right-click ▸ "Force a reaction here…" (binary) or "Force a four-phase reaction here…"
    (ternary section), choose the type and the phases; the dialog shows the reaction as it runs on cooling.
    * Binary: **X → Y + Z** (eutectic type: eutectic, eutectoid, monotectic, metatectic), **Y + Z → X**
      (peritectic type: peritectic, peritectoid, syntectic) or **X → Y** (congruent, X stable above).
    * Ternary four-phase reactions: **class I** W → X + Y + Z (ternary eutectic type, W inside the triangle),
      **class II** W + X → Y + Z (U type, a quadrilateral with diagonals W–X and Y–Z), **class III**
      X + Y + Z → W. T is free (a four-phase reaction is invariant); its target is typed in the Want column. It is
      drawn on the section it was added on, with every pair of corners joined.
    * The reaction need not exist. With its T ticked (the default) and at least one composition, it is evaluated
      at that point as ESPEI evaluates ZPF data: each phase alone at its wanted composition (its own global minimum
      there) gives G and μ, and each phase's distance from their common plane must go to 0 (20 J/mol tolerance) —
      which is exactly the reaction at that T and those compositions. Only single-phase solves are needed, so this
      works however far the database is from the reaction, and several reactions at different temperatures can
      be forced together. A phase whose composition is unticked counts at its best point. With T unticked the
      reaction is solved for instead (T free), which needs handles near an existing three- or four-phase state.
    * Besides that, three things are required: it is the stable state, with every other phase at least 50 J/mol
      above its tie plane (a phase's own curve away from its corner only must not go below it); its phases are on
      the chosen sides of the mass balance (e.g. a eutectic's liquid between the solids; handles placed otherwise
      stop the run with a message, since parameters cannot move them); and it runs the chosen way, i.e. the side
      stable above has the higher entropy. The history notes say which of these is still missing.
    * New handles start where each phase is on the map (its nearest boundary), when that gives the chosen
      arrangement.
    * Example (Cu-Mg): forcing L → FCC + CuMg2 at 820 K, x(L) = 0.45, x(FCC) = 0.08 with five parameters: the
      Laves phase starts 6290 J/mol more stable; after 3 iterations the eutectic is on the map at 819.9 K and Laves
      only forms below 503 K.
    * Example (Al-Cr-Ni): from rough handles, L → L12 + B2 + B2#2 (class I) is found at 1556.2 K; asked for as
      class III it reports "runs the other way (ΔS −11 J/mol/K)", as class II "phases not on their sides"; a 1600 K
      target is met in one iteration. Given at a point (1600 K and four compositions), it is met in one iteration
      and the exact solver then finds it at 1599.8 K within 0.004 of each composition.
  * **Stoichiometry:** each phase's reachable compositions come from its sublattice model:
    * a single composition (line compound): its handle is grey and cannot move, and its composition is not a target;
      on a binary invariant, pressing it drags the temperature line instead;
    * a line, e.g. (Fe)(Ni,Cr), where x(Fe) is fixed and Ni and Cr exchange: its handle slides along that line, and
      typed targets are projected onto it;
    * otherwise free.
    This applies to binary invariants (e.g. CuMg₂ in the CuMg₂ + liquid + Laves eutectic), congruent points and tie
    triangles.
  * **Robust starts:** if the map used for the optimisation does not contain the feature, the starting phase states
    are built from the target's compositions: each phase is sampled at T and the lowest-energy state near the
    corner is used. pycalphad's mapping can find different triangles for equal energies compiled in two ways, so
    plain coefficients chosen as parameters are converted at once and the diagram is mapped again, before you pick
    targets.
  * **Several targets at once:** all targets are optimised together. A target you add but don't drag keeps its
    current position as the goal, so it **holds that feature in place**. For example, move the Laves melting point
    while holding the CuMg₂ melting point and the Mg-side eutectic.
  * **Parameters:** "Rows shown in table" uses every VV symbol listed in the parameter table after its filters (for
    a TDB without VV symbols: every plain coefficient listed); "Selected rows" uses only the selected rows, VV
    or plain coefficients. Adding a target to an empty list fills in the VV symbols automatically, but never makes
    plain coefficients parameters on its own. Any parameter can be unticked.
  * **Freezing phases:** "Vary parameters of:" has one tick box per phase. Untick a phase, e.g. LIQUID, to freeze
    every parameter of that phase; a VV symbol shared with a frozen phase is frozen too. The freeze is kept when the
    list is refilled. This is the simplest way to stop a fit from changing a phase that affects the whole diagram.
  * **Method:** each iteration solves the invariant directly (pycalphad's solver with the middle-composition phase
    fixed at zero amount and T free, about 0.3 ms). It builds a finite-difference Jacobian and takes a damped
    least-squares (Levenberg–Marquardt) step in limit-scaled parameters. That is the most downhill step for the
    linearised problem and, with more parameters than targets, the smallest one.
  * **Per-iteration limit:** each parameter changes by at most max(100 % of its current value, floor). The floors
    are a 50000 J/mol, b 50 J/mol/K, c 7, d 0.05, e 5e-5, f 5e7, each about 50 kJ/mol at 1000 K. The percentage,
    the floors and per-parameter overrides ("Max Δ / iter") are editable.
  * **Norm term (optional):** adds weight × Σ ((p − centre)/floor)² to the cost, where a target off by one tolerance
    costs 1. The centre is zero (keep parameters small) or the starting values (stay close to them).
    * 0.001: does almost nothing unless a parameter grows to ~100× its floor, i.e. it only stops blow-ups;
    * 1: strong;
    * 100: keeps parameters as small as possible, even at the cost of the targets.
    With the norm on, iterations continue after the targets are met while the total still decreases. In the Cu-Mg
    test, a weight of 0.05 toward zero reached the same Laves target with parameters about half as large.
  * **Stopping:** when every target is within tolerance (1 K, 0.1 at.% by default) or after the maximum number of
    iterations.
  * **Metastable targets:** a step that makes a target metastable (another phase becomes more stable there) is
    rejected and shortened by default. The run stops if every step toward the goal would do that. With the option
    off, such iterations are accepted and flagged in the history.
  * **Undo:** the final iteration is applied as one undo step and the diagram is mapped again. The iteration
    history lets you apply any earlier iteration instead, e.g. "a few steps in that direction", or revert to the
    start. Ctrl+Z works too. The change table shows each parameter's start value, value and Δ/limit; red means
    the parameter hit its limit.
  * **Boundary nodes:** right-click a phase boundary line ▸ "Add boundary node", then drag the node. The target is
    that boundary passing through the node.
    * **Binary:** at the node's temperature, the phase's boundary composition is solved as a two-phase equilibrium.
    * **Ternary section:** the two-phase equilibrium is solved a short way into the region along the tie line from
      the node. The residual is how far the tie line's end lies from the node, along the tie line.
  * **Live drag** (on by default): pressing a target handle computes, once, how every target responds to every
    chosen parameter, including the held features and the norm. That takes about a second on Cu-Mg.
    * **While you drag:** the parameters follow from that linear model in well under a millisecond per mouse move.
      Filled magenta dots show where the feature is predicted to be, and the diagram redraws when you pause.
    * **Accuracy:** good within one per-iteration limit of change. Further out the dots stop following: release and
      press again to re-linearize at the new parameters.
    * **Undo:** each drag is one undo step.
    * **Example:** a 12 K drag of the Cu-Mg eutectic predicted 992.9 K and the re-map gave 993.7 K, with the other
      invariants held.
  * **Targets across views:** each target belongs to the diagram it was added on, which is shown in the target
    list. One run can mix targets from binary diagrams and from ternary sections at different temperatures. Run it
    from any diagram; "Map all views" refreshes the others afterwards.
  * **Hold everything else:** one tick box. Every other invariant, congruent point and tie triangle of the targets'
    diagrams is then held where it is, within 5 K / 1 at.%. In the Cu-Mg test, moving the Laves maximum by 26 K moved
    nothing else by more than about 2 K; without the hold, other features moved 130–180 K.
  * **Fit the loaded ZPF data** (tick box): the driving forces of the loaded ZPF datasets of the targets' systems are
    added as residuals, with σ = 1000 J/mol per point. This works together with dragged targets, holds, locks and
    the norm, or alone, as a pure data fit of the chosen parameters. The history shows the ZPF score of each
    iteration. Dataset weights apply.
  * **Fit the thermochemical data** (tick box): the same for the loaded thermochemical data (residuals in ESPEI's
    σ / weight). Use it together with the ZPF data so the diagram doesn't improve at the expense of the energies. On
    Cu-Mg from the parameter-generation database, a ZPF-only fit took the ZPF score from 1379 to 432 J/mol but the
    thermochemical score from 1.1σ to 9.5σ; fitting both reached 413 J/mol at 2.2σ.
  * **Reject steps that create artifacts** (on by default): every candidate step is checked with the artifact scan,
    and a step that creates a new one is shortened instead. Example, Cu-Mg from the parameter-generation database:
    * data-only fit without the guard: ZPF 1379 → 176 J/mol, but with high-temperature miscibility gaps in the
      liquid, FCC and Laves phases;
    * with the guard: 1379 → 209 J/mol, no artifacts, and much smaller parameter changes.
  * **Runaway guard:**
    * **total-change cap:** over one run, a parameter moves at most N× its per-iteration limit, 5 by default;
    * **dominance note:** when one parameter carries more than 80 % of a step, the history says so, because the
      other parameters barely affect the targets and that one is being pushed hard.
    * **parameter leverage:** after a run, each parameter's tooltip in "Parameters to vary" gives how many
      tolerances the targets move when it moves by its per-iteration limit (at the start of the run). Parameters
      with almost no leverage are greyed, and pairs that act almost identically on the targets (e.g. a and b of one
      term against a single isotherm) are named under the result: the targets cannot tell them apart, so fitting
      both lets them drift to large opposite values. Untick one, or add a target at another temperature.
  * **Error vs value** (right-click a parameter in "Parameters to vary"): a window plotting the optimizer's error,
    Σ (miss / tolerance)² over the targets, held features and fitted data (plus the norm), as that one parameter
    is swept around its current value with every other value as it is.
    * One curve per target, one for the held features and one per kind of data, with the total in black. Values
      where a target cannot be solved (it disappears or changes type) are red crosses on the axis.
    * Range: ± 0.1 to 10 × the parameter's per-iteration limit (±1 by default), 31 values, then a finer look
      between the neighbours of the lowest one.
    * It shows what the single leverage number cannot: where the minimum is, how sharply the targets pin the
      parameter down (a narrow V) or not at all (flat), kinks where a phase appears, and targets pulling in
      opposite directions.
    * Double-click the plot, or right-click ▸ Set … (here / lowest error), to set the parameter there (one undo
      step). It is a slice, not an uncertainty: the other parameters stay fixed, so a parameter that trades off
      with another (see "acting alike" above) looks better pinned down than it is.
    * A sweep is about 30–40 solves of every target (a second or two for one invariant; longer with ZPF data), so it
      is not recomputed on every edit: the window says when the parameters changed, and Recompute runs it again.
  * **Side effects:** only the targets are constrained. Other features (e.g. a neighbouring eutectic) can still move,
    so add the ones that matter as held targets or use "Hold everything else", and vary only the parameters of the
    phases taking part.
* **ESPEI data from your targets and marks** (first version, to be refined with use):
  * **Optimize ▸ Export as ESPEI data…** writes the targets, at their wanted positions, as ESPEI ZPF datasets, one
    per system.
  * **Right-click ▸ Mark data point here** records a point read off, for example, a literature image. It's
    interpreted from the nearest computed boundary ("LIQUID boundary of LIQUID + FCC_A1") and collected in a "Marked
    points" dataset. That dataset is drawn and scored like any ZPF data and saved with "Save marks…" (Data tab).
  * ESPEI's own dataset checker accepts both kinds of file.
* **Compare with another TDB** (File menu): draws another file, such as a published assessment or an earlier
  version, as the grey ghost instead of the checkpoint. With ZPF data loaded, its score appears next to yours, e.g.
  "ZPF 700 J/mol (Cu-Mg-generated.tdb 1379)". Both databases stay compiled side by side, so redraws are not slowed.
  File ▸ Stop Comparing goes back to the checkpoint ghost.
* **ESPEI MCMC polish** (Tools menu): a short ESPEI MCMC run from the current values, using your own ESPEI
  installation. You choose its Python, e.g. an environment with the fast `backend: cg`. Give an ESPEI input YAML as
  a template so its tags, prior and data weights are kept, or the phase models and datasets folder. Only unlocked VV
  parameters are fitted, through ESPEI's `symbols`. The best sample is applied as one undo step. Example: Cu-Mg, 21
  parameters, 5 iterations with `backend: cg` took 8 s and raised ln p from −4886 to −4814.
* **Files.**
  * **Save TDB** writes only the numbers that changed; the rest of the file stays byte-identical.
  * **Projects** (`*.tdbtweak`) store the TDB path, subsystem, diagram settings, image calibrations, ZPF files,
    any unsaved edits, the optimizer's targets (forced ones too), its chosen parameters and settings, and unsaved
    marked points.
  * **Last session:** every minute and on quitting, the session is saved and reopened at the next start (start with
    `--fresh` to skip that). Unsaved edits are kept by the periodic save, as crash recovery, but not when you quit
    with "Discard". They are restored only if the TDB file is unchanged.
  * **Tidy Values When Saving** (File menu, off by default): before saving, values edited since opening are rounded
    to 5 significant figures. A value keeps more digits where rounding would move its term by more than 0.5 J/mol at
    1000 K. With data loaded, the rounded set is checked against the ZPF and thermochemical scores, and roundings
    that change them noticeably are left out. The rounding is one undo step.
  * **Save as Next Version** (Ctrl+Alt+V) writes `name_v2.tdb`, then `_v3`, and so on. **Show Changes…** (Ctrl+D)
    is a line diff of your edits against the file as opened or last saved.
  * **Export Clean TDB…** writes a copy for sharing or publication: every VV symbol written as its number into the
    expressions that use it (`VV0021+VV0020*T` → `-34437.6+11.4282*T`), terms that become zero dropped, and the
    `FUNCTION VVxxxx` lines no longer used removed. Before writing, every phase of the current system is compared
    with the database as it is now (Gibbs energy at endmembers, the equal mixture and a few random constitutions at
    300–2500 K); a difference is reported before anything is written. The open TDB keeps its VV symbols.

## Why redraws are fast

Each editable number is a pycalphad *parameter*: a symbol whose value is supplied at run time. The models and
compiled energy functions are built once for each database structure, element set and phase set. An edit only writes
the new value into `PhaseRecordFactory.param_values`, so nothing is re-parsed or recompiled.

* **VV symbols** are always parameters.
* **A plain coefficient** becomes a parameter the first time it is edited. That one change recompiles once; after
  that it is as fast as a VV edit.

pycalphad's mapping does not pass parameter values to the `Workspace` it uses for starting points. On 0.12 that
fails with "Parameter symbol mismatch"; on 0.11 it silently used the values stored in the database. `engine.py`
patches this. `tests/test_engine.py` checks that an in-place edit gives exactly the map of a full reload, with both
solvers.

pycalphad also builds the disordered part of an order-disorder phase (BCC_A2 inside B2, FCC_A1 inside L12) without
the parameter symbols, so inside the ordered phase those numbers kept their placeholder value, 0. `engine.SymbolModel`
passes the symbols on. Before this fix, a VV symbol or edited coefficient of BCC_A2 or FCC_A1 counted as 0 in B2 or
L12 (Al-Cr-Ni 1273 K with the BCC and liquid coefficients as parameters: 6 invariants mapped instead of 3).

Measured on an M-series Mac, pycalphad 0.12.0:

| System | Map after an edit |
|---|---|
| Cu-Mg binary, 500–1500 K, pycalphad solver | ~0.75 s |
| Cu-Mg binary, column generation | ~0.5 s |
| Al-Cr-Ni 1273 K section, 2 % steps | ~3 s |
| Al-Cr-Ni isopleth, x(Cr) = 0.1 | ~14 s (pycalphad's isopleth strategy) |
| Fast redraw (warm start) after a nudge: Cu-Mg / Al-Cr-Ni section | ~0.5 s / ~1.4 s |
| "Map all views", 4 Cu-Mg views / 3 Al-Cr-Ni sections (process pool, warm) | 1.2 s / 3.2 s (sequential: 2.9 s / 8.4 s) |

"Map all views" uses a pool of worker processes. It is started in the background once two views are saved, and its
first run includes process start-up.

## Caveats

* pycalphad's mapping can be very sensitive to tiny changes. In Al-Cr-Ni at 1273 K, moving one ternary liquid
  coefficient by 1e-6 J/mol changes the number of lines (14 ↔ 16) and drops a B2+B2+L1₂ invariant. If a feature
  appears or vanishes after a small edit, nudge the value or the step size before trusting it.
* The engine relies on pycalphad 0.12 internals (`pycalphad>=0.12,<0.13` is pinned).

## Later ideas

* **Map cross-check:** re-check a finished map with point equilibria (or the column-generation solver) on a coarse
  grid and mark lines where they disagree. This would matter if pycalphad's mapping fragility turns out to be a
  frequent problem.
* **Comparison report** (PDF of views, scores, parameter changes, artifact checks): parked, needs discussion of what
  is useful.
* **Marked points / exported targets:** the first version is in; how points are interpreted and grouped into
  tie-lines needs iterating with real use.
* **Parameter ties:** keep e.g. L1 = 0 or a fixed b/a ratio during optimization (locks cover the common case).
* **Literature points by hand + automatic classification:** you mark points on an image, and a model classifies
  them (liquidus, solvus, invariant, which phases) and proposes corrections. This would be an alternative to
  automatic digitizing, which is fragile on real figures. They could then become targets or ESPEI ZPF datasets.

## Tests

`.venv/bin/python -m pytest` covers the TDB model, calibration maths, units, the ZPF loader, and the in-place vs
reload maps (both solvers).
