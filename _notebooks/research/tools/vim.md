---
title: Vim
updated: 2027-01-02
order: 1
tags: [tools, vim]
aliases: [Vi, Neovim, Vim Motions]
---

> **Why it matters.** Sooner or later you will need to edit a file on a server with no graphical editor: a config in `/etc`, a training script on a compute node (a cluster machine that runs jobs), or the text that describes a commit when you run `git commit`. Vim is a text editor that runs in the terminal. Some version of it, or of its older relative `vi`, is installed on almost every Linux machine, and on many of them it is what `git` opens. Ten minutes are enough to learn how to open a file, change it, save it and get out again. With more practice, its short commands let you make most changes without touching the mouse or holding down the arrow keys.

**Builds on:** [[The Shell and the Filesystem]] · [[SSH and Remote Servers]]<br>**Leads to:** [[Git on the Command Line]] · [[tmux and Long-Running Jobs]]
{: .nb-path}

## Why an editor in the terminal

Over SSH you only have a terminal: a grid of characters and a keyboard. There is no mouse-driven window to open. You have three options:

- Edit on your laptop and copy the files across. Every change needs a copy step, and if you forget one, the server runs an older version than the one you are looking at.
- Use a remote-editing tool such as VS Code Remote-SSH, whose window is on your laptop while the files stay on the server. It has to run a helper program on the server, and compute nodes often do not allow that.
- Use an editor that runs *inside* the terminal. It needs nothing but the SSH connection.

Of the editors that run in the terminal, Vim or its relative `vi` is the one you are most likely to find already installed. The reason is its history:

- `vi` was written by Bill Joy in 1976. It is part of POSIX, the standard that describes what a Unix system (the family Linux belongs to) should contain, so some version of it exists on almost every such system.
- Vim ("Vi IMproved", Bram Moolenaar, 1991) is what you usually get when you type `vi` or `vim` on Linux today.
- Neovim (2014) is a separate version developed from Vim's code. It has the same keys, turns on more useful settings from the start, and can be extended in the programming language Lua. Everything in this note works in both.

On a fresh Ubuntu server, `vi` may be a smaller version called vim-tiny, which does not colour your code and can undo only a little. If you have admin rights, `sudo apt install vim` installs the full editor. Otherwise ask the admin, or use what is there: the keys for moving, changing and saving are the same.

The second reason to learn Vim is how it changes text. In most editors you select text with the mouse and then type. In Vim you describe the change with a few letters that stand for words: `ci"` is "**c**hange **i**nside the quotes `"`", and `dap` is "**d**elete **a** **p**aragraph". Once you know a few of these words, you can combine them, and that is the main subject of this note.

## Opening, editing, saving and quitting

Start with the steps you need every time. Open a file:

```bash
vim train.py          # open (or create) train.py
vim +42 train.py      # open with the cursor on line 42 (useful when an error message names line 42)
view config.yaml      # open read-only, so you cannot change it by accident
```

You land in **Normal mode**, where keys are commands, not text. If you start typing right away, the letters do not appear on the screen: `x` deletes a character, `u` undoes the last change, and `d` waits for you to say what to delete. To type text:

1. Press `i`. The bottom line shows `-- INSERT --`. Now keys insert text.
2. Press `Esc` to return to Normal mode. If you do not know which mode you are in, press `Esc`; in Normal mode it does nothing.
3. Type `:w` and Enter to write (save). The `:` opens a command line at the bottom of the screen.
4. Type `:q` and Enter to quit. `:wq` (or `:x`, or `ZZ`) saves and quits.
5. Type `:q!` and Enter to quit and throw away everything since the last save. Use it if you have changed something by accident.

If Vim refuses to quit with `E37: No write since last change`, you have unsaved edits: choose `:wq` or `:q!`. If you opened several files, `:qa!` quits all of them.

Three other things can confuse you at the start:

- **The frozen screen.** If you press `Ctrl-s` by habit, many terminals stop showing anything new, and Vim seems to hang. In a terminal, `Ctrl-s` is an old command for "pause the output". Press `Ctrl-q` to continue.
- **The swap-file warning.** Vim keeps unsaved changes in a hidden swap file (`.train.py.swp`). If you open a file and see `E325: ATTENTION Found a swap file`, either the file is already open in another Vim (maybe in a forgotten tmux window, see [[tmux and Long-Running Jobs]]) or an earlier session crashed. Press `q` to quit and find the other Vim, or `r` to recover the unsaved changes. Vim only offers `d` to delete the swap file when the process that made it is gone. Do not choose "Edit anyway" while the other Vim is still open. Each of the two has its own copy of the file, and the one that saves last overwrites the changes of the other.
- **Arrow keys that type letters.** In vim-tiny started as `vi`, an arrow key pressed in Insert mode opens a new line with a stray letter (`A` to `D`) instead of moving the cursor, because the editor imitates the original `vi`. The terminal sends an arrow key as three characters, `Esc`, `O` and a letter from `A` to `D`. Read one by one, they mean: leave Insert mode, open a new line, type the letter. Press `Esc` and type `:set nocompatible` to turn that off, or move only in Normal mode, where the arrows work.

## Why Vim has modes

In most editors a letter key always types that letter, so every command needs the mouse or extra keys held down at the same time, such as `Ctrl-Shift-K`. In Vim's Normal mode the letter keys are free for commands, so the most common ones are a single key: `w` moves one word forward, `x` deletes a character, `.` repeats the last change. The price is that you have to switch to Insert mode when you want to type text, and back to Normal mode afterwards. Figure 1 shows the four modes you will use.

<figure class="nb-fig">
<svg viewBox="0 0 560 265" width="560" role="img" aria-label="Vim modes: Normal in the middle, Insert, Visual and Command-line around it, with the keys that switch between them">
<rect class="fm" x="10" y="80" width="120" height="50" rx="6"/>
<rect class="c2" x="10" y="80" width="120" height="50" rx="6"/>
<text class="tb tc" x="70" y="101">Insert</text>
<text class="ts tc" x="70" y="117">type text</text>
<rect class="fm" x="220" y="80" width="120" height="50" rx="6"/>
<rect class="c1" x="220" y="80" width="120" height="50" rx="6"/>
<text class="tb tc" x="280" y="101">Normal</text>
<text class="ts tc" x="280" y="117">move, delete, copy</text>
<rect class="fm" x="430" y="80" width="120" height="50" rx="6"/>
<rect class="c3" x="430" y="80" width="120" height="50" rx="6"/>
<text class="tb tc" x="490" y="101">Visual</text>
<text class="ts tc" x="490" y="117">select, then act</text>
<rect class="fm" x="190" y="200" width="180" height="50" rx="6"/>
<rect class="cm" x="190" y="200" width="180" height="50" rx="6"/>
<text class="tb tc" x="280" y="221">Command-line</text>
<text class="ts tc" x="280" y="237">:w  :q  :%s  /search</text>
<line class="c1" x1="220.0" y1="96.0" x2="138.0" y2="96.0"/>
<polygon class="f1" points="130.0,96.0 138.0,92.0 138.0,100.0"/>
<text class="ts tc" x="175" y="89">i  a  A  o</text>
<line class="c2" x1="130.0" y1="116.0" x2="212.0" y2="116.0"/>
<polygon class="f2" points="220.0,116.0 212.0,120.0 212.0,112.0"/>
<text class="ts tc" x="175" y="133">Esc</text>
<line class="c1" x1="340.0" y1="96.0" x2="422.0" y2="96.0"/>
<polygon class="f1" points="430.0,96.0 422.0,100.0 422.0,92.0"/>
<text class="ts tc" x="385" y="89">v  V  Ctrl-v</text>
<line class="c3" x1="430.0" y1="116.0" x2="348.0" y2="116.0"/>
<polygon class="f3" points="340.0,116.0 348.0,112.0 348.0,120.0"/>
<text class="ts tc" x="385" y="133">Esc, or d y &gt;</text>
<line class="c1" x1="265.0" y1="130.0" x2="265.0" y2="192.0"/>
<polygon class="f1" points="265.0,200.0 261.0,192.0 269.0,192.0"/>
<text class="ts" x="257" y="170" text-anchor="end">:  /  ?</text>
<line class="cm" x1="295.0" y1="200.0" x2="295.0" y2="138.0"/>
<polygon class="t" fill-opacity="0.45" points="295.0,130.0 299.0,138.0 291.0,138.0"/>
<text class="ts" x="303" y="170">Enter or Esc</text>
<text class="ts tc" x="280" y="40">You start in Normal mode, and every other mode returns to it.</text>
</svg>
<figcaption>Figure 1. Vim's main modes. You start in Normal mode. Insert mode is for typing, Visual mode for selecting a region before acting on it, and the Command-line for searches and for commands that start with a colon (<code>:w</code>, <code>:%s</code>). <code>Esc</code> always leads back to Normal mode. The keys next to the arrows are explained below.</figcaption>
</figure>

The usual ways into Insert mode differ only in where the cursor goes first:

```text
i    insert before the cursor          a    append after the cursor
I    insert at the first non-blank     A    append at the end of the line
o    open a new line below             O    open a new line above
```

`A` and `o` are worth learning at once: "add something at the end of this line" and "add a line after this one" are among the most common edits in code.

## Moving around

In Normal mode the cursor moves with *motions*, keys that each stand for one way to move. In the list, a *blank* is a space or a tab. The ones to learn first:

```text
h j k l        left, down, up, right (the arrow keys also work)
w  b  e        next word start, back to a word start, end of the word
W  B  E        the same, but a "WORD" is anything between spaces (x.shape[0] is one WORD)
0  ^  $        start of line, first non-blank character, end of line
gg  G          first line, last line;  42G  goes to line 42
f(  t(         jump onto / just before the next "(" on this line;  ;  repeats the jump
%              jump to the matching bracket: ( ) [ ] { }
/loss          search forward for "loss";  n  next match,  N  previous;  ?  searches backward
*              search for the word under the cursor
Ctrl-d Ctrl-u  half a page down / up
```

Why `hjkl`? Bill Joy's terminal, the ADM-3A, printed its arrows on those keys. They stayed because your right hand already rests there when you type, so it does not have to reach for the arrow keys. You do not have to use them; the arrow keys work. The word and search motions save much more. If the word `learning_rate` is three lines down and 17 characters to the right, the arrow keys need 3 + 17 = 20 presses. `/lea` and Enter need 5, as long as no other "lea" comes first.

What counts as a "word" for `w`, `b` and `e`? A run of letters, digits and underscores, or a run of other non-blank characters. So `model.train()` is four words: `model`, `.`, `train`, `()`. An empty line also counts as a word. The capital versions (`W`, `B`, `E`) treat everything between spaces as one WORD, so `model.train()` is a single step for `W` but four for `w`.

Most motions take a **count**: `5j` moves down five lines, `3w` three words. With `:set relativenumber` (in the settings file at the end of this note), the left margin shows how many lines each line is away from the cursor. If the line you want has an 8 next to it, type `8j`.

How much do motions save? Figure 2 counts it on a real file: the fewest keystrokes that put the cursor on a target word, once with only the four keys `h j k l` and once with counts and the other motions too.

<figure class="nb-fig">
<img src="/assets/img/notebook/vim-keystrokes.png" alt="Two panels. a: cumulative distributions of the keystrokes needed for 600 random trips from a cursor position to a word start up to 30 lines away in a 336-line Python training script. With motions, every trip takes 1 to 7 keys and the median is 4; with h j k l only, trips take from 2 to 138 keys and the median is 25. b: median keystrokes against the number of lines between cursor and target: with h j k l the median rises from 10 on the same line to 34 at 26 to 30 lines; with motions it stays between 2 and 5." loading="lazy">
<figcaption>Figure 2. The fewest keys needed to reach a word, for 600 random trips in a 336-line Python file. (a) With only <code>h j k l</code> the median trip takes 25 keys, which means that half of the trips take more; with counts, word motions and <code>f</code>/<code>t</code> it takes 4. (b) The median by distance. With <code>h j k l</code> it grows to 34 keys for words 26 to 30 lines away. With motions it stays at 2 to 5, because a count makes long jumps short: 20 lines down is <code>20j</code>, 3 keys. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: train.py from Karpathy's nanoGPT (2022, MIT licence). Figure drawn for this notebook (computed).</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="vim-motions" data-config='{}'></div>
<figcaption>Try it: click the text (or Tab to it) and type Vim keys; the box only reads keys while it has focus. Move with w, b, e, 0 and $, then try 3w, dw, d2w, cw (type a word, then Esc), x, dd, u to undo, Ctrl-r to redo, and . to repeat the last change. The line below names each command as Vim reads it. The buttons send the same keys on a phone.</figcaption>
</figure>

## Combining operators and motions

Vim's editing commands are built from parts, like short sentences:

$$
\text{operator} \; + \; \text{count} \; + \; \text{motion or text object}
$$

The operator is the verb: what to do. The motion says how far to do it, from the cursor to the place where the motion would take you. The count is optional. For example, `d` means delete and `w` moves to the next word, so `dw` deletes from the cursor to the next word, and `d2w` deletes two words. The common operators (a *register* is a place where Vim keeps copied or deleted text, and to *yank* is Vim's word for copying):

```text
d    delete (the text goes into a register, so it is really "cut")
c    change: delete, then enter Insert mode
y    yank (copy)
>    indent          <    unindent          =    re-indent
gU   uppercase       gu   lowercase
```

Combine any operator with any motion:

```text
dw     delete to the start of the next word
d2w    delete two words (2dw is the same)
d$     delete to the end of the line (D is short for it)
cw     change to the end of the word, then type the replacement
dt)    delete up to, but not including, the next ")"
y3j    copy this line and the three below
>G     indent from here to the end of the file
```

An operator typed twice acts on whole lines: `dd` deletes the line, `yy` copies it, `cc` changes it, `>>` indents it, and `3dd` deletes three lines. `x` deletes the character under the cursor, and `p` puts (pastes) what you last deleted or yanked after the cursor (`P` before it). So `ddp` swaps two lines: `dd` removes the current line, the cursor is then on the next one, and `p` puts the removed line below it. In the same way `xp` swaps two characters, which turns `teh` into `the` with the cursor on the `e`.

Because every operator works with every motion, one new motion gives you several new commands. Learn `}` (jump to the next blank line) and you can also use `d}`, `y}`, `c}` and `>}`.

### Text objects

Motions measure from the cursor. **Text objects** select a whole thing around the cursor, wherever the cursor is inside it. They only work after an operator (or in Visual mode). `i` means "inner", only the contents, and `a` means "a whole one", the contents plus the surrounding quotes, brackets or space. In `name = "adam"`, `di"` leaves `name = ""`, while `da"` removes the quotes as well:

```text
iw  aw     a word (aw includes the space after it)
i"  a"     inside / around double quotes;  also i'  i`
i(  a(     inside / around parentheses;  also i[  i{  i<   (ib = i(, iB = i{)
ip  ap     a paragraph: lines up to the next blank line
it  at     inside / around an HTML or XML tag
```

Suppose the cursor is anywhere between the brackets of `optimizer = AdamW(params, lr=3e-4)`. Then `ci(` deletes `params, lr=3e-4` and puts you in Insert mode between the brackets. `di"` empties a string, `yap` copies a paragraph (a function separated by blank lines), and `dap` deletes it. You never need to move to the start of the thing first.

### Undo, redo and the dot

- `u` undoes the last change; press it again to go further back. `Ctrl-r` redoes.
- A whole Insert-mode session (from `i` to `Esc`) is one change, so one `u` removes it all.
- `.` repeats the last change at the cursor position.

The dot repeats whole commands, including the text you typed: `cw`, then `new_name`, then `Esc` is one change, so `.` does all of it again. This gives a quick way to rename a variable in a few places: search for it with `/old_name`, type `cw`, then `new_name` and `Esc`, then press `n` to jump to the next match and `.` to repeat the change. Skip a match you want to keep with another `n`.

### Visual mode

When you would rather see what you are about to change, select first. `v` starts a character selection, `V` a line selection, and `Ctrl-v` a rectangular *block*. Extend the selection with any motion, then apply an operator: `d`, `y`, `c`, `>`, `gU`.

Use block mode to change the same column in several lines. To comment out five lines of Python:

```text
Ctrl-v     start a block selection on the first line
4j         extend it down four lines (the block is one column wide)
I          insert before the block
#          type the comment character and a space
Esc        Vim copies what you typed onto every selected line
```

`gv` reselects the last selection, so after indenting a block with `>` you can type `gv>` to indent it once more.

## Search and replace

Vim's `:s` command replaces text. It is written like the substitute command of `sed` ([[Pipes and Text Processing]]): an `s`, then the old text and the new text between slashes:

```text
:s/old/new/          replace the first "old" on the current line
:s/old/new/g         every "old" on the current line (g = global within the line)
:%s/old/new/g        every line in the file (% = the range "all lines")
:%s/old/new/gc       the same, but ask y/n at each match (c = confirm)
:10,20s/old/new/g    only lines 10 to 20
:%s/\<lr\>/learning_rate/g    whole word only: \< and \> match word boundaries
```

In code, use the `/gc` form. It stops at each match and shows it in its line, so you can answer `n` at the `lr` inside `clr_scheduler`. If you select lines in Visual mode first and press `:`, Vim writes `:'<,'>` for you, which means "from the first to the last selected line", so the substitution applies to the selection only. After a search, `:noh` turns the match highlighting off.

Search patterns are regular expressions, the small language for describing text from [[Pipes and Text Processing]]. In Vim, `.` `*` `^` `$` mean the same as in `grep`. The signs `+`, `?`, `|` and the brackets for groups need a backslash in front; without one they stand for themselves. If a pattern starts with `\v`, you can leave these backslashes out, as in `grep -E`. For example, "train or val, followed by _loss" is `/\(train\|val\)_loss` or, shorter, `/\v(train|val)_loss`. Both find `train_loss` and `val_loss`.

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"cwd":"/home/alice/projects/vit","tasks":[{"prompt":"Open config.yaml in vim.","hint":"vim config.yaml (vi config.yaml works too)","check":{"type":"editor_open","path":"/home/alice/projects/vit/config.yaml"}},{"prompt":"Change lr from 3e-4 to 1e-4, then save with :w (stay in the editor).","hint":"/3e then Enter puts the cursor on the 3 of 3e-4; r1 replaces it with a 1. Then type :w and press Enter.","check":[{"type":"file_contains","path":"/home/alice/projects/vit/config.yaml","text":"lr: 1e-4"},{"type":"file_not_contains","path":"/home/alice/projects/vit/config.yaml","text":"3e-4"}]},{"prompt":"Delete the line debug: true with dd and save.","hint":"G jumps to the last line (debug: true), dd deletes it, then :w and Enter.","check":[{"type":"file_not_contains","path":"/home/alice/projects/vit/config.yaml","text":"debug"},{"type":"file_contains","path":"/home/alice/projects/vit/config.yaml","text":"lr: 1e-4"}]},{"prompt":"Make any change (x deletes a character), try :q, then quit without saving.","hint":"x, then :q and Enter: Vim refuses with E37 because the buffer changed. :q! and Enter quits and throws the change away.","check":[{"type":"editor_closed"},{"type":"vim_ex","regex":"^q!$"}]},{"prompt":"Open config.yaml again, rename batch_size to bs with :%s, then save and quit.","hint":"vim config.yaml, then :%s/batch_size/bs/g and Enter, then :wq and Enter.","check":[{"type":"file_contains","path":"/home/alice/projects/vit/config.yaml","text":"bs: 128"},{"type":"file_not_contains","path":"/home/alice/projects/vit/config.yaml","text":"batch_size"},{"type":"editor_closed"}]},{"prompt":"Back in the shell, print the file to check all three edits.","hint":"cat config.yaml","check":[{"type":"command_matches","regex":"^\\s*cat\\s+.*config\\.yaml"},{"type":"output_contains","text":"lr: 1e-4"},{"type":"output_contains","text":"bs: 128"},{"type":"output_not_contains","text":"debug"}]}]}'></div>
<figcaption>Try it: a practice shell with a small Vim inside. Work through the tasks on config.yaml: open it, edit, save with :w, refuse and force a quit, substitute with :%s, then cat the result. Keys go to the editor only while it has focus (click it); Esc stays in the editor. The line below names each Vim command as it runs, and the buttons send Esc, :, arrows, i, dd and u on a phone.</figcaption>
</figure>

## Registers and the clipboard

Every deleted or yanked (copied) text goes into a **register**. Most programs have one clipboard, which holds only the last thing you copied. Vim has many registers, each with a name that starts with `"`:

```text
""        the unnamed register: what p pastes by default
"0        the last yank (deletes do not overwrite it)
"1 .. "9  the last nine line-wise deletes, newest first
"a .. "z  named registers you fill on purpose:  "ayy  copies a line into a,  "ap  pastes it
"_        the black hole: "_dd deletes without touching any register
"+  "*    the system clipboard (only in a Vim built with clipboard support)
:reg      shows what every register holds
```

This explains something that surprises many beginners: you yank a line, delete another line, press `p`, and get the deleted line. The delete overwrote the unnamed register. The yank is still in `"0`, so `"0p` pastes it.

**The clipboard over SSH.** You may expect `"+y` to copy text from the server to your laptop. It does not, because the `"+` register is the clipboard of the machine Vim runs on. Over SSH that is the server, which has no screen and no clipboard. (`vim --version` shows `+clipboard` if this Vim supports one at all, `-clipboard` if not.) Three things work:

- **Select with the terminal.** Your terminal emulator (on your laptop) can copy whatever is on screen. If Vim's mouse support is on, hold `Shift` (on macOS often `Option`) while selecting so the terminal, not Vim, handles the mouse. Turn line numbers off first (`:set nonu nornu`) so they are not copied too.
- **OSC 52.** This is the name of a special string of characters. When a program on the server prints it, many terminals do not show it but put the text it contains into the clipboard of your *laptop*. Neovim 0.10 and later turn it on by themselves over SSH if the terminal reports support and you have not set the `clipboard` option. Inside tmux this check can fail; from 0.11 on, `let g:clipboard = 'osc52'` forces it. Vim 9.2 (2026) comes with an optional `osc52` package (`:help package-osc52`); older versions need a small plugin. If you work inside tmux, it can pass the string on to your terminal.
- **Pasting in.** To bring text from your laptop into Vim, go into Insert mode and use the paste shortcut of your terminal. Old Vim versions treat the pasted text as if you had typed it and add their own indentation to every line, so each line starts further to the right than the one before. Recent Vim and Neovim can tell a paste from typing and avoid this. If it still happens, run `:set paste` before pasting and `:set nopaste` after.

## Files, buffers, windows and tabs

You can work on many files in one Vim session, without leaving the editor each time. Three words have a special meaning in Vim:

- A **buffer** is a file loaded in memory. `:e utils.py` opens a file (Tab completes the name); `:ls` lists buffers; `:b 2` or `:b util` switches to one; `:bn` and `:bp` cycle.
- A **window** is a view on a buffer. `:sp file` splits horizontally, `:vsp file` vertically. `Ctrl-w` followed by `h`, `j`, `k` or `l` moves between windows; `Ctrl-w w` cycles; `:q` closes the current window. Two windows can show different parts of one long file.
- A **tab page** is a layout of windows: `:tabnew file`, then `gt` and `gT` to switch. In most other editors each open file has its own tab. In Vim a tab holds a whole arrangement of windows, for example a script on the left and its config on the right.

A few commands connect Vim to the shell:

```text
:!python train.py --dry-run     run a shell command, see its output, return to Vim
:r !date                         read a command's output into the file below the cursor
:w                               write first: the shell sees the file on disk, not Vim's buffer
```

To compare two config files side by side, run `vimdiff a.yaml b.yaml` (or `vim -d a.yaml b.yaml`). `]c` and `[c` jump between differences.

A file such as `/etc/hosts` belongs to root, the administrator, and a normal user may not change it. `sudo vim /etc/hosts` would run the whole editor as root, together with your settings and every plugin you installed, and a mistake or a bad plugin could then change any file on the system. Use `sudoedit /etc/hosts` instead. It copies the file, opens the copy with your own editor as your own user, and writes it back with root rights only when you quit. Set `export EDITOR=vim` in `~/.bashrc` so that `sudoedit`, `git commit` and `crontab -e` all pick Vim (see [[Users, Permissions and Scripts]]).

## Recording a macro

The dot repeats only one change. If an edit has several steps and must be made on many lines, record the keys as a *macro* and play them back. `qa` starts recording into register `a` (the status line shows `recording @a`), you perform the edit once, and `q` stops. `@a` replays it, `@@` replays the last macro again, and `10@a` replays it ten times.

For example, a file lists one name per line, and you want to turn each line, such as `batch_size`, into a Python list item, `"batch_size",`. With the cursor on the first line, type:

```text
qa         start recording into register a
I"         insert a quote at the start of the line, then press Esc
A",        append a quote and a comma at the end, then press Esc
j0         move to the start of the next line
q          stop recording
10@a       do the same on the next ten lines
```

The `j0` matters: it ends the recording on the next place to edit, so each replay sets up the following one.

If you see `recording` in the status line and did not mean to, you hit `q` by accident: press `q` again to stop. Similarly, `q:` opens a "command-line window" listing old commands; `:q` closes it.

## A minimal vimrc

Vim reads `~/.vimrc` at startup (Neovim reads `~/.config/nvim/init.vim` or `init.lua`). This file is called the *vimrc* and holds your settings. Without one, Vim shows no line numbers and indents with tabs. The lines below change this and a few other things for writing Python. Put them in `~/.vimrc` on every server you use. You can copy the file with `scp`, which copies files over SSH, or keep it in a Git repository together with your other settings files ([[Git on the Command Line]]).

```vim
" ~/.vimrc: a small, safe starting point
set nocompatible              " Vim behaviour, not 1976 vi behaviour
syntax on                     " syntax colours
filetype plugin indent on     " per-language settings and indentation

set number relativenumber     " line numbers; others shown relative to the cursor (for counts like 5j)
set ruler showcmd             " cursor position, and the keys of a half-typed command
set scrolloff=5               " keep 5 lines visible above and below the cursor

set ignorecase smartcase      " search ignores case, unless the pattern has a capital
set incsearch hlsearch        " show matches while typing; highlight them (clear with :noh)

set expandtab                 " Tab inserts spaces: Python's style guide asks for 4 spaces
set tabstop=4 shiftwidth=4 softtabstop=4
set autoindent                " a new line keeps the indentation of the previous one

set backspace=indent,eol,start  " Backspace can delete anything in Insert mode
set wildmenu                  " a menu for Tab completion of :e filenames and commands
set hidden                    " allow switching buffers without saving first
set mouse=a                   " optional: click to move, scroll with the wheel (Shift-select to copy)
```

Quotes start comments in a vimrc. Each `set` line is an ordinary command, so you can try one in a running Vim first (`:set relativenumber`) and keep it if you like it. `:set tabstop?` shows the current value of an option, and `:help 'tabstop'` explains it. Learn the built-in commands before you add plugins. If you depend on twenty plugins, you will miss them on every new server where they are not installed.

The line `set expandtab` matters for Python in particular, because Python uses the indentation to see which lines belong together. A tab looks as wide as 4 or 8 spaces, depending on the editor. If one line is indented with a tab and the next with spaces, they can look equal to you while Python cannot tell whether they are, and it stops with `TabError: inconsistent use of tabs and spaces`. With `expandtab`, every indent is plain spaces. To find tabs that are already in a file, search with `/\t`, where `\t` stands for a tab; `:retab` replaces them by spaces.

## How to learn it, and where else it lives

- **`vimtutor`.** Run `vimtutor` in a terminal. It is a 30-minute interactive lesson inside Vim itself, shipped with every full Vim install (Neovim has `:Tutor`). Do it once, then again a week later.
- **Use it for small things first.** Commit messages, config edits, quick fixes on the server. Keep your usual editor for big work until Vim feels natural.
- **Learn one new thing a week.** A motion (`f`, `%`), a text object (`ci(`), the dot. Each new motion or text object works with all the operators you already know.
- **Vim mode elsewhere.** You can use the same keys in many other programs: VS Code has the VSCodeVim extension (and a Neovim-backed one), JetBrains IDEs have IdeaVim, JupyterLab and many browsers have Vim-key extensions, and Obsidian has a setting for it. Bash itself has a vi mode (`set -o vi` in `~/.bashrc`): press `Esc` on the command line and edit it with Vim motions. And `less` and `man` already use `j`, `k`, `/` and `n`, as you saw in [[Pipes and Text Processing]]. Not every terminal program does: in `htop`, a plain `k` opens the menu that kills a process.

## Cheat sheet

The commands from this note in one place. Learn the first four lines first.

| keys | meaning |
|---|---|
| `i` / `Esc` | enter Insert mode / back to Normal mode |
| `:w` / `:q` / `:wq` / `:q!` | save / quit / save and quit / quit without saving |
| `u` / `Ctrl-r` | undo / redo |
| `.` | repeat the last change |
| `h j k l` | left, down, up, right |
| `w b e` | next word, back a word, end of word |
| `0 ^ $` | start of line, first non-blank, end of line |
| `gg` / `G` / `42G` | first line / last line / line 42 |
| `/text` then `n N` | search forward, next and previous match |
| `f(` / `%` | jump to the next "(" on the line / to the matching bracket |
| `x` / `dd` / `D` | delete a character / a line / to end of line |
| `dw` / `cw` / `d2w` | delete a word / change a word / delete two words |
| `ci(` / `di"` / `dap` | change inside brackets / empty a string / delete a paragraph |
| `yy` / `p` / `P` | copy a line / paste after / paste before |
| `o` / `A` | open a line below / append at line end |
| `v` / `V` / `Ctrl-v` | select characters / lines / a block |
| `>>` / `<<` | indent / unindent a line |
| `:%s/old/new/gc` | replace everywhere, confirming each match |
| `:e file` / `:ls` / `:b N` | open a file / list buffers / switch to buffer N |
| `:sp` / `:vsp` / `Ctrl-w w` | split / split vertically / next window |

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">What do you type to rename the variable `lr` to `learning_rate` everywhere in the file, without touching the `lr` inside `clr_scheduler`, and see each match before it changes?</summary>

`:%s/\<lr\>/learning_rate/gc`. `%` applies it to every line, `\<` and `\>` match word boundaries so `clr_scheduler` is skipped, `g` replaces every match on a line, and `c` asks y/n at each one.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The cursor is somewhere inside the brackets of `optimizer = AdamW(params, lr=3e-4)`. Which three keys delete `params, lr=3e-4` and leave you typing the replacement?</summary>

`ci(`: the operator `c` (change) with the text object `i(` (inside parentheses). It works wherever the cursor is inside the brackets, so you do not need to move to the start first.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You yank a line with `yy`, delete another line with `dd`, press `p`, and the deleted line appears instead of the yanked one. Why, and how do you paste the yank?</summary>

The delete overwrote the unnamed register, which `p` pastes by default. The last yank is still in register `0`, so `"0p` pastes it (see [Registers and the clipboard](#registers-and-the-clipboard)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Opening `train.py` shows `E325: ATTENTION Found a swap file`. What does it mean, and what should you do before editing?</summary>

Either the file is already open in another Vim, perhaps in a forgotten tmux window, or an earlier session crashed and left unsaved changes. Press `q`, find and close the other Vim, or reopen and press `r` to recover the changes; do not "Edit anyway": both would have their own copy of the file, and the one that saves last would overwrite the other's changes.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does learning the single motion `}` (jump to the next blank line) give you several new editing commands at once?</summary>

Commands are built as operator + count + motion, and any operator combines with any motion. So `}` immediately gives `d}`, `y}`, `c}` and `>}`, and counts such as `d2}` (see [The grammar](#combining-operators-and-motions)).

</details>

## Learn more

- `vimtutor` (built in): the interactive 30-minute lesson. In Vim, `:help user-manual` opens the full user manual; its first chapters follow the same path as this note.
- [The Missing Semester of Your CS Education, "Editors (Vim)"](https://missing.csail.mit.edu/2020/editors/): MIT's lecture on Vim's modes, the editing language, and customization, with exercises.
- [Vim](https://www.vim.org/) and [Neovim](https://neovim.io/): the official sites, with documentation and downloads.
- Drew Neil, *Practical Vim*: a book of short recipes that teaches the operator + motion grammar and the dot command especially well.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Keystrokes to reach a word, computed on <code>train.py</code> of nanoGPT (336 lines of Python). For 600 random trips from a cursor position to the start of a word at most 30 lines away, a program tried the possible key sequences from every cursor position (a shortest-path search) and kept the shortest. Every key press counts as one, so <code>20j</code> counts 3. The cursor moves as in Vim: <code>j</code> and <code>k</code> remember their column when they cross a shorter line.

(a) With only <code>h j k l</code> the median trip takes 25 keys and one in ten takes 54 or more. Adding counts (<code>12j</code>, <code>3w</code>), word motions, <code>0 ^ $</code> and <code>f</code>/<code>t</code> brings the median to 4 and the worst trips to 7.

(b) The median with <code>h j k l</code> grows with distance, from 10 keys on the same line to 34 at 26 to 30 lines away; with motions it stays at 2 to 5, because a count makes a jump of 20 lines (<code>20j</code>, 3 keys) almost as cheap as a jump of 2. A <code>/</code> search was shorter still on only 6% of these trips; it pays off when you know the word but not where it is. Some motions were left out of the calculation (<code>gg</code>, the WORD motions, <code>H M L</code> for the top, middle and bottom of the screen, and marks, which are saved positions), so the real counts with motions can be lower.

</div>
