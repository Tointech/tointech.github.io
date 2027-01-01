---
title: Vim
updated: 2027-01-01
order: 1
tags: [tools, vim]
aliases: [Vi, Neovim, Vim Motions]
---

> **Why it matters.** Sooner or later you will need to edit a file on a server with no graphical editor: a config in `/etc`, a training script on a compute node, the message `git commit` opens for you. Some `vi` is installed on almost every Linux machine, and Vim is the editor `git` opens on many of them. Ten minutes of Vim gets you safely in and out of any file. A few weeks of practice turns its small "editing language" into the fastest way to change code over SSH.

**Builds on:** [[The Shell and the Filesystem]] · [[SSH and Remote Servers]]<br>**Leads to:** [[Git on the Command Line]] · [[tmux and Long-Running Jobs]]
{: .nb-path}

## Why an editor in the terminal

Over SSH you only have a terminal: a grid of characters and a keyboard. There is no mouse-driven window to open. Your options are to edit on your laptop and copy files across (slow, and easy to get out of sync), to use a remote-editing tool such as VS Code Remote-SSH (great when it works, but it needs a server process on the remote machine and is often blocked on compute nodes), or to use an editor that runs *inside* the terminal. Vim is the standard choice for that last option.

- `vi` was written by Bill Joy in 1976. It is part of the POSIX standard, so some version of it exists on almost every Unix system.
- Vim ("Vi IMproved", Bram Moolenaar, 1991) is what you usually get when you type `vi` or `vim` on Linux today.
- Neovim (2014) is a modern fork of Vim with the same keys, better defaults and Lua scripting. Everything in this note works in both.

On a fresh Ubuntu server, `vi` may be a stripped-down build called vim-tiny (no syntax colours, limited undo). If you have admin rights, `sudo apt install vim` gives you the full editor; otherwise ask the admin, or use what is there, since the core keys are the same.

The second reason to learn Vim is speed. Most editors are built around typing. Vim is built around *changing* text that already exists, which is most of what programmers do. Instead of selecting text with the mouse, you describe the change in a few keystrokes: `ci"` means "change inside the quotes", `dap` means "delete a paragraph". That idea, a small language for edits, is what makes Vim worth the learning curve, and it is the main subject of this note.

## Opening, editing, saving and quitting

Start with the five things that get you out of trouble. Open a file:

```bash
vim train.py          # open (or create) train.py
vim +42 train.py      # open with the cursor on line 42 (useful with a line number from a traceback)
view config.yaml      # open read-only, so you cannot change it by accident
```

You land in **Normal mode**, where keys are commands, not text. This is why typing into Vim for the first time does strange things: `d`, `x` and `u` delete and undo instead of appearing on screen. To type:

1. Press `i`. The bottom line shows `-- INSERT --`. Now keys insert text.
2. Press `Esc` to return to Normal mode. When in doubt, press `Esc`. Pressing it twice is harmless.
3. Type `:w` and Enter to write (save). The `:` opens a command line at the bottom of the screen.
4. Type `:q` and Enter to quit. `:wq` (or `:x`, or `ZZ`) saves and quits.
5. Type `:q!` and Enter to quit and throw away your changes. Use it whenever you are lost.

If Vim refuses to quit with `E37: No write since last change`, you have unsaved edits: choose `:wq` or `:q!`. If you opened several files, `:qa!` quits all of them.

Three traps that have nothing to do with Vim's modes:

- **The frozen screen.** If you press `Ctrl-s` by habit, many terminals stop drawing output (an old flow-control feature called XOFF). Nothing is broken: press `Ctrl-q` to resume.
- **The swap-file warning.** Vim keeps unsaved changes in a hidden swap file (`.train.py.swp`). If you open a file and see `E325: ATTENTION Found a swap file`, either the file is already open in another Vim (maybe in a forgotten tmux window, see [[tmux and Long-Running Jobs]]) or an earlier session crashed. Press `q` to quit and find the other Vim, or `r` to recover the unsaved changes. Vim only offers `d` to delete the swap file when the process that made it is gone. Do not just choose "Edit anyway" on a shared project: two editors on one file means one person's save silently overwrites the other's.
- **Arrow keys that type letters.** In vim-tiny started as `vi`, an arrow key pressed in Insert mode opens a new line with a stray letter (`A` to `D`) instead of moving the cursor, because the editor imitates the original `vi`. Press `Esc` and type `:set nocompatible` to turn that off, or move only in Normal mode, where the arrows work.

## Why Vim has modes

A normal editor has one mode: every key types a character, and commands need modifier keys (`Ctrl-Shift-K`) or the mouse. Vim gives the whole keyboard to commands in Normal mode, so the most frequent actions are single unshifted keys: `w` moves a word, `x` deletes a character, `.` repeats the last change. You type text in short bursts, then return to Normal mode to move and change it. Figure 1 shows the four modes you will use.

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
<figcaption>Figure 1. Vim's main modes. Normal mode is home: Insert mode is for typing, Visual mode for selecting a region before acting on it, and the Command-line for ex commands (<code>:w</code>, <code>:%s</code>) and searches. <code>Esc</code> always leads back home.</figcaption>
</figure>

The usual ways into Insert mode differ only in where the cursor goes first:

```text
i    insert before the cursor          a    append after the cursor
I    insert at the first non-blank     A    append at the end of the line
o    open a new line below             O    open a new line above
```

`A` and `o` are worth learning at once: "add something at the end of this line" and "add a line after this one" are among the most common edits in code.

## Moving around

In Normal mode the cursor moves with *motions*. The ones to learn first:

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

Why `hjkl`? Bill Joy's terminal, the ADM-3A, printed its arrows on those keys. They stayed because they sit under your right hand: you never leave the home row. You do not have to use them; the arrow keys work. But word and search motions are where the speed is. Moving to `learning_rate` three lines down is `/lea` and Enter, not twenty arrow presses.

What counts as a "word" for `w`, `b` and `e`? A run of letters, digits and underscores, or a run of other non-blank characters. So `model.train()` is four words: `model`, `.`, `train`, `()`. An empty line also counts as a word. The capital versions (`W`, `B`, `E`) treat everything between spaces as one WORD, which is often what you want in code.

Most motions take a **count**: `5j` moves down five lines, `3w` three words. With `:set relativenumber` (in the vimrc below), the left margin shows how far each line is from the cursor, so you can read the count off the screen.

How much do motions save? Figure 2 counts it on a real file: the fewest keystrokes that put the cursor on a target word, with and without them.

<figure class="nb-fig">
<img src="/assets/img/notebook/vim-keystrokes.png" alt="Two panels. a: cumulative distributions of the keystrokes needed for 600 random trips from a cursor position to a word start up to 30 lines away in a 336-line Python training script. With motions, every trip takes 1 to 7 keys and the median is 4; with h j k l only, trips take from 2 to 138 keys and the median is 25. b: median keystrokes against the number of lines between cursor and target: with h j k l the median rises from 10 on the same line to 34 at 26 to 30 lines; with motions it stays between 2 and 5." loading="lazy">
<figcaption>Figure 2. The fewest keys needed to reach a word, for 600 random trips in a 336-line Python file. (a) With only <code>h j k l</code> the median trip takes 25 keys; with counts, word motions and <code>f</code>/<code>t</code> it takes 4. (b) Arrow-key cost grows with distance, up to 34 keys at 26 to 30 lines away, while motions stay at 2 to 5: with a count, a jump of 20 lines (<code>20j</code>) costs 3 keys. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: train.py from Karpathy's nanoGPT (2022, MIT licence). Figure drawn for this notebook (computed).</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="vim-motions" data-config='{}'></div>
<figcaption>Try it: click the text (or Tab to it) and type Vim keys; the box only reads keys while it has focus. Move with w, b, e, 0 and $, then try 3w, dw, d2w, cw (type a word, then Esc), x, dd, u to undo, Ctrl-r to redo, and . to repeat the last change. The line below names each command as Vim reads it. The buttons send the same keys on a phone.</figcaption>
</figure>

## Combining operators and motions

Here is the idea that makes Vim different. Editing commands are built like short sentences:

$$
\text{operator} \; + \; \text{count} \; + \; \text{motion or text object}
$$

The operator is the verb. The motion says how far it reaches. The common operators:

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

An operator typed twice acts on whole lines: `dd` deletes the line, `yy` copies it, `cc` changes it, `>>` indents it, and `3dd` deletes three lines. `x` deletes the character under the cursor, and `p` puts (pastes) what you last deleted or yanked after the cursor (`P` before it). So `ddp` swaps two lines, and `xp` swaps two characters.

The payoff is that learning one new motion gives you a new command for *every* operator. Learn `}` (jump to the next blank line) and you get `d}`, `y}`, `c}` and `>}` too. That is why Vim users say they "speak" Vim instead of memorizing shortcuts.

### Text objects

Motions measure from the cursor. **Text objects** select a whole thing around the cursor, wherever the cursor is inside it. They only work after an operator (or in Visual mode). `i` means "inner" (the contents), `a` means "a" (contents plus the surrounding quotes, brackets or space):

```text
iw  aw     a word (aw includes the space after it)
i"  a"     inside / around double quotes;  also i'  i`
i(  a(     inside / around parentheses;  also i[  i{  i<   (ib = i(, iB = i{)
ip  ap     a paragraph: lines up to the next blank line
it  at     inside / around an HTML or XML tag
```

The cursor is anywhere inside `optimizer = AdamW(params, lr=3e-4)`. Then `ci(` deletes `params, lr=3e-4` and puts you in Insert mode between the brackets. `di"` empties a string, `yap` copies a paragraph (a function separated by blank lines), and `dap` deletes it. You never need to move to the start of the thing first.

### Undo, redo and the dot

- `u` undoes the last change; press it again to go further back. `Ctrl-r` redoes.
- A whole Insert-mode session (from `i` to `Esc`) is one change, so one `u` removes it all.
- `.` repeats the last change at the cursor position.

The dot is the most powerful key in Vim, and the grammar is what makes it useful: because `cw` + `new_name` + `Esc` is one change, `.` can replay it. A classic way to rename a variable in a few places: search for it with `/old_name`, type `cw`, then `new_name` and `Esc`, then press `n` to jump to the next match and `.` to repeat the change. Skip a match you want to keep with another `n`.

### Visual mode

When you would rather see what you are about to change, select first. `v` starts a character selection, `V` a line selection, and `Ctrl-v` a rectangular *block*. Extend the selection with any motion, then apply an operator: `d`, `y`, `c`, `>`, `gU`.

Block mode is handy for columns. To comment out five lines of Python:

```text
Ctrl-v     start a block selection on the first line
4j         extend it down four lines (the block is one column wide)
I          insert before the block
#          type the comment character and a space
Esc        Vim copies what you typed onto every selected line
```

`gv` reselects the last selection, so after indenting a block with `>` you can type `gv>` to indent it once more.

## Search and replace

Vim's `:s` command is sed's substitute (see [[Pipes and Text Processing]]) running inside the editor:

```text
:s/old/new/          replace the first "old" on the current line
:s/old/new/g         every "old" on the current line (g = global within the line)
:%s/old/new/g        every line in the file (% = the range "all lines")
:%s/old/new/gc       the same, but ask y/n at each match (c = confirm)
:10,20s/old/new/g    only lines 10 to 20
:%s/\<lr\>/learning_rate/g    whole word only: \< and \> match word boundaries
```

The `/gc` form is the safe habit in code: it shows each match in context before changing it, so `lr` inside `clr_scheduler` stays untouched. If you select lines in Visual mode first and press `:`, Vim fills in the range `:'<,'>` for you, so the substitution applies to the selection only. After a search, `:noh` turns the match highlighting off.

Search patterns are regular expressions with Vim's own flavour: `.` `*` `^` `$` work as usual, but `+`, `?`, `|` and grouping brackets need a backslash. Starting a pattern with `\v` ("very magic") makes it behave like the extended regex you know from `grep -E`. For example, `/\(train\|val\)_loss` and `/\v(train|val)_loss` both find `train_loss` and `val_loss`.

<figure class="nb-fig">
<div class="nb-widget" data-widget="terminal" data-config='{"cwd":"/home/alice/projects/vit","tasks":[{"prompt":"Open config.yaml in vim.","hint":"vim config.yaml (vi config.yaml works too)","check":{"type":"editor_open","path":"/home/alice/projects/vit/config.yaml"}},{"prompt":"Change lr from 3e-4 to 1e-4, then save with :w (stay in the editor).","hint":"/3e then Enter puts the cursor on the 3 of 3e-4; r1 replaces it with a 1. Then type :w and press Enter.","check":[{"type":"file_contains","path":"/home/alice/projects/vit/config.yaml","text":"lr: 1e-4"},{"type":"file_not_contains","path":"/home/alice/projects/vit/config.yaml","text":"3e-4"}]},{"prompt":"Delete the line debug: true with dd and save.","hint":"G jumps to the last line (debug: true), dd deletes it, then :w and Enter.","check":[{"type":"file_not_contains","path":"/home/alice/projects/vit/config.yaml","text":"debug"},{"type":"file_contains","path":"/home/alice/projects/vit/config.yaml","text":"lr: 1e-4"}]},{"prompt":"Make any change (x deletes a character), try :q, then quit without saving.","hint":"x, then :q and Enter: Vim refuses with E37 because the buffer changed. :q! and Enter quits and throws the change away.","check":[{"type":"editor_closed"},{"type":"vim_ex","regex":"^q!$"}]},{"prompt":"Open config.yaml again, rename batch_size to bs with :%s, then save and quit.","hint":"vim config.yaml, then :%s/batch_size/bs/g and Enter, then :wq and Enter.","check":[{"type":"file_contains","path":"/home/alice/projects/vit/config.yaml","text":"bs: 128"},{"type":"file_not_contains","path":"/home/alice/projects/vit/config.yaml","text":"batch_size"},{"type":"editor_closed"}]},{"prompt":"Back in the shell, print the file to check all three edits.","hint":"cat config.yaml","check":[{"type":"command_matches","regex":"^\\s*cat\\s+.*config\\.yaml"},{"type":"output_contains","text":"lr: 1e-4"},{"type":"output_contains","text":"bs: 128"},{"type":"output_not_contains","text":"debug"}]}]}'></div>
<figcaption>Try it: a practice shell with a small Vim inside. Work through the tasks on config.yaml: open it, edit, save with :w, refuse and force a quit, substitute with :%s, then cat the result. Keys go to the editor only while it has focus (click it); Esc stays in the editor. The line below names each Vim command as it runs, and the buttons send Esc, :, arrows, i, dd and u on a phone.</figcaption>
</figure>

## Registers and the clipboard

Every delete and yank goes into a **register**, Vim's name for a clipboard slot. There are several:

```text
""        the unnamed register: what p pastes by default
"0        the last yank (deletes do not overwrite it)
"1 .. "9  the last nine line-wise deletes, newest first
"a .. "z  named registers you fill on purpose:  "ayy  copies a line into a,  "ap  pastes it
"_        the black hole: "_dd deletes without touching any register
"+  "*    the system clipboard (only in a Vim built with clipboard support)
:reg      shows what every register holds
```

The common surprise: you yank a line, delete another line, press `p`, and get the deleted line. The delete overwrote the unnamed register. The yank is still in `"0`, so `"0p` pastes it.

**The clipboard over SSH** is a frequent frustration, and the reason is simple: the `"+` register talks to the clipboard of the machine Vim runs on. Over SSH that is the server, which has no screen and no clipboard. Run `vim --version` and look for `+clipboard` or `-clipboard`; on servers it is usually absent, or present but useless. What works:

- **Select with the terminal.** Your terminal emulator (on your laptop) can copy whatever is on screen. If Vim's mouse support is on, hold `Shift` (on macOS often `Option`) while selecting so the terminal, not Vim, handles the mouse. Turn line numbers off first (`:set nonu nornu`) so they are not copied too.
- **OSC 52.** Many modern terminals accept a special escape sequence that lets a remote program set your *local* clipboard. Neovim 0.10 and later turn it on by themselves over SSH if the terminal reports support and you have not set the `clipboard` option. Inside tmux this check can fail; from 0.11 on, `let g:clipboard = 'osc52'` forces it. Vim 9.2 (2026) comes with an optional `osc52` package (`:help package-osc52`); older versions need a small plugin. tmux can pass it through too.
- **Pasting in.** When you paste a block of code into Insert mode, old Vim versions auto-indent every line again and the code drifts to the right. Recent Vim and Neovim recognize a terminal paste (bracketed paste) and avoid this. If you still see the staircase, run `:set paste` before pasting and `:set nopaste` after.

## Files, buffers, windows and tabs

You can work on many files in one Vim session, which saves restarting Vim over SSH. The words are precise:

- A **buffer** is a file loaded in memory. `:e utils.py` opens a file (Tab completes the name); `:ls` lists buffers; `:b 2` or `:b util` switches to one; `:bn` and `:bp` cycle.
- A **window** is a view on a buffer. `:sp file` splits horizontally, `:vsp file` vertically. `Ctrl-w` followed by `h`, `j`, `k` or `l` moves between windows; `Ctrl-w w` cycles; `:q` closes the current window. Two windows can show different parts of one long file.
- A **tab page** is a layout of windows: `:tabnew file`, then `gt` and `gT` to switch. In Vim a tab is a workspace, not one per file, which surprises people from other editors.

A few commands connect Vim to the shell:

```text
:!python train.py --dry-run     run a shell command, see its output, return to Vim
:r !date                         read a command's output into the file below the cursor
:w                               write first: the shell sees the file on disk, not Vim's buffer
```

To compare two config files side by side, run `vimdiff a.yaml b.yaml` (or `vim -d a.yaml b.yaml`). `]c` and `[c` jump between differences.

Editing a root-owned file such as `/etc/hosts`: instead of running the whole editor as root with `sudo vim`, which also runs your plugins and vimrc as root, use `sudoedit /etc/hosts`. It copies the file, opens the copy with your own editor as your own user, and writes it back with root rights only when you quit. Set `export EDITOR=vim` in `~/.bashrc` so that `sudoedit`, `git commit` and `crontab -e` all pick Vim (see [[Users, Permissions and Scripts]]).

## Recording a macro

When the same edit must be made on many lines and `.` is not enough (the edit has several steps), record it. `qa` starts recording into register `a` (the status line shows `recording @a`), you perform the edit once, and `q` stops. `@a` replays it, `@@` replays the last macro again, and `10@a` replays it ten times.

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

Vim reads `~/.vimrc` at startup (Neovim reads `~/.config/nvim/init.vim` or `init.lua`). The defaults are conservative, and a dozen lines make Vim much nicer for Python. Put this in `~/.vimrc` on every server you use; it is one small file to copy with `scp` or keep in a dotfiles Git repository ([[Git on the Command Line]]).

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

Quotes start comments in a vimrc. Each `set` line is an ordinary command, so you can try one in a running Vim first (`:set relativenumber`) and keep it if you like it. `:set tabstop?` shows the current value of an option, and `:help 'tabstop'` explains it. Resist adding plugins until you know the built-in commands; a plugin manager and twenty plugins make every new server feel broken.

Why `expandtab` matters for Python in particular: Python 3 refuses code that mixes tabs and spaces in a way that makes the indentation ambiguous (`TabError: inconsistent use of tabs and spaces`), and a tab looks like 4 or 8 spaces depending on who displays it. With `expandtab`, every indent is plain spaces. To find stray tabs in a file, search with `/\t`; `:retab` converts existing tabs using the current settings.

## How to learn it, and where else it lives

- **`vimtutor`.** Run `vimtutor` in a terminal. It is a 30-minute interactive lesson inside Vim itself, shipped with every full Vim install (Neovim has `:Tutor`). Do it once, then again a week later.
- **Use it for small things first.** Commit messages, config edits, quick fixes on the server. Keep your usual editor for big work until Vim feels natural.
- **Learn one new thing a week.** A motion (`f`, `%`), a text object (`ci(`), the dot. Because of the grammar, each one multiplies with what you already know.
- **Vim mode elsewhere.** Once the motions are in your fingers, you can keep them everywhere: VS Code has the VSCodeVim extension (and a Neovim-backed one), JetBrains IDEs have IdeaVim, JupyterLab and many browsers have Vim-key extensions, and Obsidian has a setting for it. Bash itself has a vi mode (`set -o vi` in `~/.bashrc`): press `Esc` on the command line and edit it with Vim motions. And `less` and `man` already use `j`, `k`, `/` and `n`, as you saw in [[Pipes and Text Processing]]. Not every terminal program does: in `htop`, a plain `k` opens the menu that kills a process.

## Cheat sheet

The commands below cover nearly all everyday editing; the first five are the survival kit.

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

Either the file is already open in another Vim, perhaps in a forgotten tmux window, or an earlier session crashed and left unsaved changes. Press `q`, find and close the other Vim, or reopen and press `r` to recover the changes; do not "Edit anyway", or one save will silently overwrite the other.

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

**Figure 2: all the numbers.** Keystrokes to reach a word, computed on <code>train.py</code> of nanoGPT (336 lines of Python). For 600 random trips from a cursor position to the start of a word at most 30 lines away, a shortest-path search over all cursor positions finds the fewest keys, counting every key once. The cursor moves as in Vim: <code>j</code> and <code>k</code> remember their column when they cross a shorter line.

(a) With only <code>h j k l</code> the median trip takes 25 keys and one in ten takes 54 or more. Adding counts (<code>12j</code>, <code>3w</code>), word motions, <code>0 ^ $</code> and <code>f</code>/<code>t</code> brings the median to 4 and the worst trips to 7.

(b) Arrow-key cost grows with distance, from 10 keys on the same line to 34 at 26 to 30 lines away; with motions it stays at 2 to 5, because a count makes a jump of 20 lines (<code>20j</code>, 3 keys) almost as cheap as a jump of 2. A <code>/</code> search was shorter still on only 6% of these trips; it pays off for targets you can name but not count to. The model is simplified (no <code>H M L</code>, <code>gg</code>, marks or WORD motions), so real counts with motions can be lower.

</div>
