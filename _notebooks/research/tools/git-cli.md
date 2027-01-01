---
title: Git on the Command Line
updated: 2027-01-01
order: 2
tags: [tools, git]
aliases: [Git, Branches, Commits]
---
> **Why it matters.** To trust a result, you need to be able to reproduce it. Git records exactly which code produced each run, lets you try an idea on a branch without breaking the version that works, and brings back last Tuesday's code when today's change made accuracy drop. Many people know only a few Git commands. The others are easier to learn once you know the three things Git works with: snapshots, pointers to snapshots, and a staging area in between.

**Builds on:** [[The Shell and the Filesystem]] · [[SSH and Remote Servers]] · [[Vim]] · [[Experiments and Statistics]]<br>**Leads to:** [[Job Schedulers and Slurm]] · [[CUDA, Drivers and Python Environments]] · [[PyTorch Essentials]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## How Git stores history

Git feels confusing when you think of it as a list of changes. It is simpler than that. A Git repository is a small database in the hidden `.git` folder of your project, and it stores three kinds of things:

- A **commit** is a snapshot of every tracked file in the project at one moment, plus a little metadata: the author, the time, a message, and the ID of its **parent** commit (the snapshot it came from). Git stores unchanged files only once, so a snapshot of a big project is cheap.
- Each commit is named by a **hash**: a 40-character hexadecimal ID such as `3f9a1c2…` (64 characters in repositories that use the newer SHA-256 format, the planned default of Git 3.0), computed from the commit's content and its parent's hash. If anything in the history changed, every later hash would change too. That is why a hash is a reliable fingerprint of "exactly this code": the property we will use to make experiments reproducible. Usually the first 7 characters are enough to name a commit.
- A **branch** is just a name that points to one commit. `main` does not contain the commits. It only marks the newest commit of that line of work, like a sticky note. When you commit on a branch, the new commit's parent is the old tip, and the note moves forward to the new commit.

Figure 1 contrasts the two ways a version-control system can store history.

<figure class="nb-fig">
<img src="/assets/img/notebook/git-cli-deltas-vs-snapshots.png" alt="Two diagrams of five versions of a project containing files A, B and C, laid out along a time arrow. Top (a): each file has its own chain of changes, delta 1, delta 2, attached only at the versions where it changed. Bottom (b): every version is a column listing all three files; files that did not change since the previous version are drawn with dashed outlines, meaning a link to the stored copy rather than a new one." width="600" loading="lazy">
<figcaption>Figure 1. Two ways to record history. (a) Storing each file as a chain of changes (deltas), the model of older systems such as Subversion: to rebuild version 5, the deltas must be replayed. (b) Git's model: each version is a full snapshot of the project, and a file that did not change (dashed) is not stored again but points to the identical copy already in the database.
<span class="nb-credit">Source: Scott Chacon and Ben Straub, <a href="https://git-scm.com/book/en/v2/Getting-Started-What-is-Git%3F">Pro Git</a> (2nd ed.), Sec. 1.3, Figs. 4 and 5 (stacked). CC BY-NC-SA 3.0.</span></figcaption>
</figure>

Because every commit points to its parent, the commits form a graph that only grows: a *directed acyclic graph* (DAG). A branch that splits off makes a fork in the graph, and a merge joins two lines back together with a commit that has two parents. **HEAD** is one more pointer: it says which branch (and so which commit) you currently have checked out. Figure 2 shows a small history.

<figure class="nb-fig">
<svg viewBox="0 0 560 200" width="560" role="img" aria-label="A commit graph: main has commits A to D, branch exp-lr splits off after B with commits E and F, HEAD points to exp-lr, and a tag marks C">
<line class="cm" x1="125.0" y1="70.0" x2="73.0" y2="70.0"/>
<polygon class="t" fill-opacity="0.45" points="65.0,70.0 73.0,66.0 73.0,74.0"/>
<line class="cm" x1="215.0" y1="70.0" x2="163.0" y2="70.0"/>
<polygon class="t" fill-opacity="0.45" points="155.0,70.0 163.0,66.0 163.0,74.0"/>
<line class="cm" x1="305.0" y1="70.0" x2="253.0" y2="70.0"/>
<polygon class="t" fill-opacity="0.45" points="245.0,70.0 253.0,66.0 253.0,74.0"/>
<line class="cm" x1="218.8" y1="140.0" x2="157.2" y2="85.3"/>
<polygon class="t" fill-opacity="0.45" points="151.2,80.0 159.8,82.3 154.5,88.3"/>
<line class="cm" x1="305.0" y1="150.0" x2="253.0" y2="150.0"/>
<polygon class="t" fill-opacity="0.45" points="245.0,150.0 253.0,146.0 253.0,154.0"/>
<circle class="f1" cx="50" cy="70" r="15" fill-opacity="0.3"/><circle class="c1" cx="50" cy="70" r="15"/><text class="tb tc" x="50" y="75">A</text>
<circle class="f1" cx="140" cy="70" r="15" fill-opacity="0.3"/><circle class="c1" cx="140" cy="70" r="15"/><text class="tb tc" x="140" y="75">B</text>
<circle class="f1" cx="230" cy="70" r="15" fill-opacity="0.3"/><circle class="c1" cx="230" cy="70" r="15"/><text class="tb tc" x="230" y="75">C</text>
<circle class="f1" cx="320" cy="70" r="15" fill-opacity="0.3"/><circle class="c1" cx="320" cy="70" r="15"/><text class="tb tc" x="320" y="75">D</text>
<circle class="f3" cx="230" cy="150" r="15" fill-opacity="0.3"/><circle class="c3" cx="230" cy="150" r="15"/><text class="tb tc" x="230" y="155">E</text>
<circle class="f3" cx="320" cy="150" r="15" fill-opacity="0.3"/><circle class="c3" cx="320" cy="150" r="15"/><text class="tb tc" x="320" y="155">F</text>
<rect class="fb" x="380" y="58" width="64" height="24" rx="4"/><rect class="c1" x="380" y="58" width="64" height="24" rx="4"/><text class="t tc" x="412" y="75">main</text>
<line class="cm" x1="380.0" y1="70.0" x2="343.0" y2="70.0"/>
<polygon class="t" fill-opacity="0.45" points="335.0,70.0 343.0,66.0 343.0,74.0"/>
<rect class="fb" x="380" y="138" width="64" height="24" rx="4"/><rect class="c3" x="380" y="138" width="64" height="24" rx="4"/><text class="t tc" x="412" y="155">exp-lr</text>
<line class="cm" x1="380.0" y1="150.0" x2="343.0" y2="150.0"/>
<polygon class="t" fill-opacity="0.45" points="335.0,150.0 343.0,146.0 343.0,154.0"/>
<rect class="fb" x="484" y="138" width="64" height="24" rx="4"/><rect class="c2" x="484" y="138" width="64" height="24" rx="4"/><text class="t tc" x="516" y="155">HEAD</text>
<line class="cm" x1="484.0" y1="150.0" x2="452.0" y2="150.0"/>
<polygon class="t" fill-opacity="0.45" points="444.0,150.0 452.0,146.0 452.0,154.0"/>
<line class="cm dash" x1="230" y1="86" x2="230" y2="93"/><text class="ts tc" x="230" y="106">tag: paper-v1</text>
<text class="ts" x="20" y="25">Each commit points to its parent; a branch or a tag is only a name for a commit.</text>
</svg>
<figcaption>Figure 2. A commit graph. Arrows point from each commit to its parent. <code>main</code> points to D; the branch <code>exp-lr</code> split off after B and points to F; HEAD says we are on <code>exp-lr</code>, so the next commit will become F's child and <code>exp-lr</code> will move to it. The tag <code>paper-v1</code> is a pointer that never moves, here marking the commit behind a paper's numbers.</figcaption>
</figure>

Almost every Git command is one of three things: it makes a new commit, it moves a pointer (a branch or HEAD), or it copies files between a commit and your folder. Keep that in mind and the commands below are easy to predict.

## Three places your changes live

Between your files and the history there is a middle step, the **staging area** (also called the **index**). It holds what the *next* commit will contain. So a change moves through three places, as Figure 3 shows:

1. The **working tree**: the ordinary files in your folder, which you edit.
2. The **staging area**: you copy changes here with `git add`.
3. The **repository**: `git commit` turns the staging area into a new commit.

<figure class="nb-fig">
<svg viewBox="0 0 620 175" width="620" role="img" aria-label="The working tree, the staging area and the repository, with git add, git commit and git restore moving changes between them">
<rect class="fm" x="10" y="40" width="160" height="70" rx="6"/>
<rect class="c1" x="10" y="40" width="160" height="70" rx="6"/>
<text class="tb tc" x="90" y="61">Working tree</text>
<text class="ts tc" x="90" y="77">your files on disk,</text>
<text class="ts tc" x="90" y="90">what you edit</text>
<rect class="fm" x="230" y="40" width="160" height="70" rx="6"/>
<rect class="c2" x="230" y="40" width="160" height="70" rx="6"/>
<text class="tb tc" x="310" y="61">Staging area</text>
<text class="ts tc" x="310" y="77">(the index): what the</text>
<text class="ts tc" x="310" y="90">next commit will hold</text>
<rect class="fm" x="450" y="40" width="160" height="70" rx="6"/>
<rect class="c3" x="450" y="40" width="160" height="70" rx="6"/>
<text class="tb tc" x="530" y="61">Repository</text>
<text class="ts tc" x="530" y="77">(.git): every commit,</text>
<text class="ts tc" x="530" y="90">kept for good</text>
<line class="c1" x1="170.0" y1="58.0" x2="222.0" y2="58.0"/>
<polygon class="f1" points="230.0,58.0 222.0,62.0 222.0,54.0"/>
<text class="ts tc" x="200" y="51">add</text>
<line class="c2" x1="390.0" y1="58.0" x2="442.0" y2="58.0"/>
<polygon class="f2" points="450.0,58.0 442.0,62.0 442.0,54.0"/>
<text class="ts tc" x="420" y="51">commit</text>
<line class="cm" x1="230.0" y1="94.0" x2="178.0" y2="94.0"/>
<polygon class="t" fill-opacity="0.45" points="170.0,94.0 178.0,90.0 178.0,98.0"/>
<line class="cm" x1="450.0" y1="94.0" x2="398.0" y2="94.0"/>
<polygon class="t" fill-opacity="0.45" points="390.0,94.0 398.0,90.0 398.0,98.0"/>
<text class="ts tc" x="200" y="132">git restore f</text><text class="ts tc" x="200" y="146">(throws edits away)</text>
<text class="ts tc" x="420" y="132">git restore --staged f</text><text class="ts tc" x="420" y="146">(unstages, keeps edits)</text>
<text class="ts tc" x="310" y="20">git diff compares left with middle;  git diff --staged compares middle with right</text>
</svg>
<figcaption>Figure 3. The working tree, the staging area and the repository. <code>git add</code> copies a change into the staging area and <code>git commit</code> saves the staging area as a new snapshot. Going backwards, <code>git restore --staged</code> unstages a file (your edits stay), while plain <code>git restore</code> overwrites the file on disk with the staged version and throws your edits away.</figcaption>
</figure>

Why have a staging area at all? It lets one commit hold one idea. After a day of work your folder may contain a bug fix, a new augmentation and some debugging prints. You stage and commit the bug fix alone, then the augmentation, and leave the prints out. Later, when you search the history for "when did the fix go in", there is one clean commit to find and, if needed, to undo.

## Starting and committing

Tell Git who you are, once per machine. Every commit records this name and email:

```bash
git config --global user.name  "Alice Example"
git config --global user.email "alice@example.com"
git config --global init.defaultBranch main    # name the first branch "main" in new repositories
git config --global core.editor vim            # the editor for commit messages (see the Vim note)
```

Start a repository, or copy an existing one:

```bash
git init                                       # make the current folder a repository (creates .git/)
git clone git@github.com:alice/my-project.git     # or: download a repository and its whole history
cd my-project
```

The daily loop is status, add, commit. Run `git status` constantly: it tells you which branch you are on, what is staged, what is modified but not staged, and which files Git is not tracking.

```bash
git status                     # where am I, and what changed?
git add train.py               # stage one file
git add src/                   # stage everything changed under src/
git add -p                     # go through changes hunk by hunk, answering y/n: stage only what belongs together
git commit -m "Fix off-by-one in patch sampler"    # commit what is staged, with a message
git commit                     # without -m: Git opens your editor for a longer message
```

Avoid `git add .` until your `.gitignore` is in order (see below): it stages everything in the folder, including the 2 GB checkpoint you forgot was there. `git commit -a` has the opposite gap: it commits every change to files Git already tracks, but never a new file, so the module you just created stays out of the commit.

A good commit message has a short first line (about 50 characters) saying what the commit does, in the imperative ("Add focal loss", not "added stuff"), then a blank line and, if useful, a paragraph on *why*. The why is what you will need in six months.

## Reading the history and diffs

```bash
git log --oneline                     # one line per commit: short hash and message
git log --oneline --graph --all       # the commit graph of all branches, drawn in text (like Figure 2)
git log -p --follow -- src/model.py   # the changes to one file with the diffs, also before a rename (can miss commits from merged branches)
git show 3f9a1c2                      # one commit: its message and its changes
git blame src/model.py                # who last changed each line, and in which commit
```

`git diff` answers "what changed?", and which question it answers depends on the arguments, following the three places of Figure 3:

```bash
git diff                  # working tree vs staging area: edits you have NOT staged yet
git diff --staged         # staging area vs last commit: what the next commit will contain
git diff HEAD             # working tree vs last commit: everything since you last committed
git diff main exp-lr      # between two branches (or any two commits)
git diff --stat main      # only a summary: which files changed and by how many lines
```

A common confusion: you `git add` a file and `git diff` suddenly shows nothing. The change did not vanish; it moved to the staging area, and `git diff --staged` shows it.

## Branches

A branch costs nothing (it is a 41-byte file holding a hash), so use one for every experiment or feature:

```bash
git switch -c exp-focal-loss     # create a branch at the current commit and move to it
git branch                       # list local branches; * marks the current one
git switch main                  # go back to main: Git rewrites the working tree to main's snapshot
git branch -d exp-focal-loss     # delete a branch that has been merged (-D forces it; the commits may be lost)
```

`git switch` and `git restore` (Git 2.23, 2019) split the jobs of the older all-purpose `git checkout`, which you will still see in tutorials: `git checkout -b name` is `git switch -c name`, and `git checkout -- file` is `git restore file`.

If you switch with uncommitted changes, Git carries them along when it can, and refuses when the switch would overwrite them. Then either commit them or put them aside with `git stash` (below).

**Do not switch branches under a running job.** Python reads your source files when it imports them, and some code is imported late: a module loaded only at evaluation time, or data-loader worker processes that re-import your code when they start. If you `git switch` while a three-day run is in progress, those late imports read the *other* branch's code. The safe habit is a second working directory for the same repository:

```bash
git worktree add ../my-project-exp exp-focal-loss    # a second folder with exp-focal-loss checked out
cd ../my-project-exp && python train.py ...          # run there; keep editing main in the first folder
git worktree remove ../my-project-exp                # when the experiment is done
```

Two things to know about the second folder. It starts with the tracked files only, so ignored ones such as `data/` and `.env` are missing there: pass full paths, or link them in (then write the pattern as `/data`, without the final slash, or Git treats the link as a new file). And `git worktree remove` deletes the folder. It refuses if there are modified or untracked files, but it says nothing about ignored ones, so a `checkpoints/` folder listed in `.gitignore` is gone without a warning. Write outputs to a path outside the worktree, or copy them out first.

## Merge and rebase

When an experiment branch works, its commits need to get into `main`. There are two ways, and the difference is only in the shape of the graph.

**Merge** joins two histories with a new commit that has two parents:

```bash
git switch main
git merge exp-lr            # creates a merge commit whose parents are D and F (Figure 2)
```

If `main` has not moved since the branch split off, there is nothing to join: Git simply moves the `main` pointer forward to the branch tip. This is a **fast-forward**, and no merge commit is made.

**Rebase** replays your branch's commits on top of another commit, as if you had started the branch later:

```bash
git switch exp-lr
git rebase main             # E and F are re-created as E' and F' on top of D: a straight line
```

Rebasing makes new commits (with new hashes, since their parents changed) and abandons the old ones. That gives a tidy, linear history, but it has one golden rule: **never rebase commits that someone else already has**, i.e. commits you have pushed to a shared branch.

Suppose a colleague has already pulled E and F, and you then rebase and push E' and F'. The changes are the same, but for Git these are four different commits. The colleague's copy still holds E and F, so the two histories have diverged, and merging them records every change twice. Rebase your own unpushed work freely; merge anything shared.

Figure 4 shows the two results side by side for a branch `experiment` that split off at C2 while `master` gained C3.

<figure class="nb-fig">
<img src="/assets/img/notebook/git-cli-merge-vs-rebase.png" alt="Two commit graphs with commits C0, C1, C2 in a line, then C3 on the master line and C4 on a branch called experiment, both children of C2. Top (a): a new commit C5 has two parents, C3 and C4, and master points to C5. Bottom (b): C4 is greyed out; a new commit C4-prime sits after C3 in a straight line, experiment points to C4-prime and master still points to C3." width="600" loading="lazy">
<figcaption>Figure 4. The same diverged history integrated two ways. (a) Merge: a new commit C5 with two parents, C3 and C4; the fork stays visible in the graph. (b) Rebase: the change of C4 is replayed on top of C3 as a new commit C4′ with a new hash, giving a straight line; the old C4 (grey) is abandoned, and a fast-forward of <code>master</code> to C4′ finishes the job.
<span class="nb-credit">Source: Scott Chacon and Ben Straub, <a href="https://git-scm.com/book/en/v2/Git-Branching-Rebasing">Pro Git</a> (2nd ed.), Sec. 3.6, Figs. 36 and 37 (stacked). CC BY-NC-SA 3.0.</span></figcaption>
</figure>

**Conflicts.** If both sides changed the same lines, Git stops and marks the file:

```text
<<<<<<< HEAD
lr = 3e-4
=======
lr = 1e-3
>>>>>>> exp-lr
```

To resolve it:

1. **Find out which side is yours.** In a merge, the part above `=======` is your current branch and the part below is the incoming one. In a rebase the sides are swapped: `HEAD` is the branch you are rebasing onto, and the part below is your own commit, because Git is replaying your commits one by one on top of that branch.
2. **Edit the file** to the version you want, and delete the three marker lines. Here you would keep one of the two `lr` lines.
3. **Tell Git it is settled**: `git add` the file, then run `git commit` (for a merge) or `git rebase --continue` (for a rebase).

If you get lost, `git merge --abort` or `git rebase --abort` takes you back to your last commit. Commit or stash your own edits before you start: an edit or a new file that you `git add` during the conflict is deleted by the abort.

## Working with remotes

A **remote** is another copy of the repository, usually on GitHub or GitLab, named `origin` by default. Git keeps read-only *remote-tracking branches* such as `origin/main`, which record where the remote's branches were the last time you talked to it.

```bash
git remote -v                    # which remotes exist, and their URLs
git fetch                        # download new commits; updates origin/main, never touches your files
git log --oneline main..origin/main    # commits on the remote that you do not have yet
git pull                         # fetch, then merge origin/main into your branch
git pull --rebase                # fetch, then rebase your unpushed commits on top instead
git push                         # upload your commits and move the remote branch forward
git push -u origin exp-lr        # first push of a new branch: -u remembers origin/exp-lr as its "upstream"
```

`git pull` is two steps, fetch and merge, and doing them separately on a server is a good habit: `git fetch`, look at what came in, then merge. Recent Git versions ask you to choose what `pull` should do with diverged histories; `git config --global pull.ff only` is a safe choice, since it refuses to merge unless it is a fast-forward and leaves the decision to you.

If `git push` is rejected with "Updates were rejected because the remote contains work that you do not have", someone (maybe you, from your laptop) pushed first. The two histories have now diverged, so a plain `git pull` stops with an error, both with `pull.ff only` and with Git's default settings. Say how to combine them, then push again:

- `git pull --rebase` replays your unpushed commits on top of the new ones;
- `git pull --no-rebase` makes a merge commit.

Do not reach for `git push --force`: it replaces the remote branch with yours and deletes the other commits there. If you really must overwrite (for example after rebasing your own branch), use `git push --force-with-lease`, which refuses if the remote has commits you have not fetched yet.

GitHub no longer accepts account passwords for Git over HTTPS. Use an SSH key ([[SSH and Remote Servers]]) with `git@github.com:...` URLs, or a personal access token.

## Undoing things, safely

Git can undo almost anything that was committed. It cannot undo what was never committed. Every undo command below is safe or dangerous according to that one rule.

| situation | command | what it does |
|---|---|---|
| unstage a file, keep the edits | `git restore --staged f` | safe: the staging area copies f from the last commit |
| throw away edits to a file | `git restore f` | **destructive**: uncommitted edits to f are gone for good |
| fix the last commit's message or add a forgotten file | `git commit --amend` | replaces the last commit; only before pushing |
| undo a commit that is already pushed | `git revert 3f9a1c2` | safe: adds a new commit that does the opposite |
| move the branch back, keep changes staged | `git reset --soft HEAD~1` | safe: undoes the commit, changes stay staged |
| move the branch back, keep changes in files | `git reset HEAD~1` | safe: the default, `--mixed` |
| move the branch back and erase all changes | `git reset --hard HEAD~1` | **destructive** for uncommitted work |

`HEAD~1` means "the parent of the current commit" (`HEAD~3` goes back three). The three `reset` modes all move the current branch pointer to another commit; they differ in how much of the rest they make match it:

- `--soft` moves only the branch pointer. The staging area and your files keep the newer content, so it looks as if you had just staged everything again.
- `--mixed` (the default) also resets the staging area. Your files keep the changes, unstaged.
- `--hard` also overwrites your working tree. **Any uncommitted change in any tracked file is deleted without a prompt and cannot be recovered by Git.** Before typing it, run `git status`, and if anything there is worth keeping, `git stash` it or commit it to a temporary branch first.

`git clean -fd` deletes untracked files and folders (things Git never saw, such as new scripts you did not add). That is also unrecoverable. Run `git clean -nd` first: it only lists what would be deleted. Keep the `d`: plain `git clean -n` leaves out the untracked folders that `-fd` will delete.

### The reflog

Suppose you ran `git reset --hard HEAD~3` and realize the three commits were needed. They are not gone. Git keeps a log of every position HEAD has had, the **reflog**:

```bash
git reflog                       # every place HEAD has been, newest first, e.g.  a1b2c3d HEAD@{1}: commit: Add focal loss
git switch -c rescue a1b2c3d     # make a branch at the lost commit: it is back
git reset --hard a1b2c3d         # or move the current branch back to it
```

Commits that no branch points to stay in the database and in the reflog for a while (by default about 30 days for unreachable commits, 90 days for the rest) before garbage collection removes them. So the practical rule is: **commit often, even messy work in progress**. A committed state can almost always be found again; an uncommitted one cannot.

### Stashing changes

```bash
git stash                 # save uncommitted changes to tracked files and clean the working tree
git stash -u              # the same, including untracked files
git stash list            # the saved stashes
git stash pop             # re-apply the newest stash and drop it (if it conflicts, it is kept)
```

Typical use: you are halfway through a change and need to run the clean `main` version to check a number. Stash, switch, run, switch back, pop. Stashes are easy to forget about; for anything longer than an hour, a commit on a branch is clearer.

## A .gitignore for ML projects

Git is built for text files that change by small diffs. Data and model weights break that in two ways. They are large, and every version is stored *forever*: deleting a 2 GB checkpoint in the next commit does not shrink the repository, because the old commit still contains it, and everyone who clones the project downloads it. Hosting services also enforce limits; GitHub rejects files over 100 MB.

A `.gitignore` file at the top of the repository lists patterns Git should never track. A starting point for a deep-learning project:

```bash
# .gitignore
# data and outputs: keep them outside Git, or on shared storage
/data/
/outputs/
/checkpoints/
*.pt
*.pth
*.ckpt
*.safetensors
*.h5
*.npy
# experiment trackers and logs
wandb/
runs/
lightning_logs/
# Python and notebooks
__pycache__/
*.pyc
.ipynb_checkpoints/
.venv/
# secrets
.env
*.key
```

The leading `/` ties a pattern to the folder that holds the `.gitignore`. Without it, `data/` matches a folder of that name at any depth, so the code in `src/data/` would be ignored too: `git status` never shows its new files, and everyone who clones the project is missing them.

`git check-ignore -v path/to/file` tells you which line of which ignore file matches, which helps when a file is unexpectedly ignored.

**If the file is already committed**, adding it to `.gitignore` changes nothing, because ignoring only affects untracked files. Do this instead:

1. Keep a copy of the file outside the repository. The next steps explain why.
2. Add the file to `.gitignore`, then run `git rm --cached file` to stop tracking it, and commit. Your own copy on disk stays for now.
3. Be careful with older commits. Checking out one that still tracks the file overwrites your copy without a warning, and coming back deletes it.
4. Expect the file to disappear elsewhere. The next `git pull` deletes it in every other clone, including the one on the server.

What to do with what you ignored:

- **Data**: record where it lives and how it was made (a script, a path on shared storage, a checksum) in the repository, not the data itself. For datasets of many gigabytes, this is the only option.
- **Versioned large files**: Git LFS stores large files outside the repository and keeps small pointer files in it; DVC (Data Version Control) versions datasets and pipelines alongside Git. Both are worth a look when you need versions of data, not just a path.
- **Secrets** (API keys, `WANDB_API_KEY`, cloud credentials): keep them in an ignored `.env` file or in environment variables ([[Users, Permissions and Scripts]]). If a secret is ever pushed, treat it as leaked: revoke and replace it *first*. Deleting it in a new commit does not remove it from history, and rewriting history (with a tool such as `git filter-repo`) does not reach the copies other people and services already have.
- **Notebooks**: `.ipynb` files store outputs, including images, inside the JSON, so diffs are noisy and the files grow. Clear outputs before committing, or use a tool such as `nbstripout` to do it automatically.

## A research workflow

Git becomes a lab notebook if you follow a few habits. None of them takes more than a minute.

**One branch per experiment.** Start each idea from `main` with `git switch -c exp/focal-loss`. Commit as you go, with messages that say what you tried. If the idea works, merge it into `main`; if not, leave the branch as a record, or delete it.

**Record the commit in every run.** At the start of training, save the exact commit hash and whether there were uncommitted changes, next to the config and metrics of the run:

```bash
git rev-parse HEAD                  # the full hash of the checked-out commit
git rev-parse --short HEAD          # the 7-character version
git describe --always --long --dirty  # last annotated tag (if any), commits since then, short hash; "-dirty" if tracked files changed
git status --porcelain              # prints nothing if the working tree is clean (easy to test in scripts)
```

In Python, the same in a few lines, written to the run's log or config:

```python
import subprocess

def git_state():
    run = lambda *a: subprocess.check_output(["git", *a], text=True).strip()
    return {"commit": run("rev-parse", "HEAD"),
            "dirty": run("status", "--porcelain") != ""}

print(git_state())   # e.g. {'commit': '3f9a1c2e...', 'dirty': False}
```

A "dirty" run is not reproducible from its hash alone, because the hash does not include the uncommitted edits. There are two ways out:

- **Commit before launching.** A quick work-in-progress commit is fine.
- **Save the edits with the run**: write the output of `git diff HEAD` into the run directory. That diff leaves out files Git has never seen (the `??` lines of `git status --porcelain`), so run `git add -N new_loss.py` on each of them first. It tells Git about the file without staging its content, and the diff then includes it.

Experiment trackers such as Weights & Biases can record the commit automatically, but it costs nothing to log it yourself.

Months later, `git switch --detach 3f9a1c2` (or a new branch at that hash) brings back exactly the code of that run. Detached HEAD just means HEAD points to a commit directly instead of a branch; make a branch if you want to commit from there.

**Tag the commits behind reported results.** When a table goes into a paper, tag the commit:

```bash
git tag -a paper-v1-table2 -m "Numbers in Table 2 of the conference submission"
git push origin paper-v1-table2      # tags are not pushed by plain git push
git tag                              # list tags
```

When a reviewer asks for one more ablation, you can start from exactly that code, not from today's `main`. This pairs with the reporting habits in [[Experiments and Statistics]]: seeds, configs and the commit together make a run repeatable.

**Find the commit that broke something.** If validation accuracy was 0.91 three weeks ago and is 0.86 now, and there are forty commits in between, `git bisect` finds the culprit by binary search, in about six test runs ($$\lceil \log_2 40 \rceil = 6$$) instead of forty:

```bash
git bisect start
git bisect bad                   # the current commit is bad
git bisect good paper-v1-table2  # this one was good
# Git checks out a commit in the middle; test it (a short eval), then tell Git:
git bisect good                  # or: git bisect bad
# ... repeat until Git prints "<hash> is the first bad commit"
git bisect run ../quick_eval.sh  # or let Git do the steps: the script exits with 0 for good, 1 for bad
git bisect reset                 # return to where you started
```

The test should be quick and deterministic (a fixed seed, a small fixed evaluation set); otherwise noise between runs can send the search the wrong way.

**Keep the server copy in sync through the remote.** Edit on the laptop, commit, push; on the server, `git pull`. Avoid editing the same branch in two places without pushing, and avoid copying code with `scp` around Git: you lose the record of which version ran where. If you do a quick fix on the server, commit it there and push it, so it is not lost when the scratch directory is wiped.

## Cheat sheet

The commands below cover nearly all daily Git use; anything marked destructive can lose uncommitted work.

| command | meaning |
|---|---|
| `git status` | branch, staged and unstaged changes, untracked files |
| `git add -p` | stage changes hunk by hunk |
| `git commit -m "msg"` | save the staged snapshot as a commit |
| `git log --oneline --graph --all` | the commit graph of all branches |
| `git diff` / `git diff --staged` | unstaged changes / staged changes |
| `git switch -c name` | create a branch and move to it |
| `git switch name` | move to an existing branch |
| `git merge name` | join a branch into the current one |
| `git rebase main` | replay your unpushed commits on top of main |
| `git fetch` then `git pull` | download new commits / download and merge them |
| `git push -u origin name` | first push of a new branch |
| `git restore --staged f` | unstage f, keep the edits |
| `git restore f` | discard edits to f (destructive) |
| `git revert hash` | undo a pushed commit with a new commit |
| `git reset --hard hash` | move the branch and erase uncommitted work (destructive) |
| `git reflog` | every recent position of HEAD: find lost commits |
| `git stash` / `git stash pop` | put changes aside / bring them back |
| `git rev-parse --short HEAD` | the current commit hash, for run logs |
| `git tag -a name -m "msg"` | mark a commit, e.g. the code behind a paper table |
| `git bisect start` | binary search for the commit that broke something |

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">You edit `train.py`, run `git add train.py`, and now `git diff` prints nothing. Where is your change, and which command shows it?</summary>

It is in the staging area. Plain `git diff` compares the working tree with the staging area, which now agree; `git diff --staged` compares the staging area with the last commit and shows the change.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You ran `git reset --hard HEAD~3` and then realized you need those three commits. How do you get them back?</summary>

Run `git reflog`, find the line where HEAD was at the newest of the three commits, and make a branch there with `git switch -c rescue <hash>` (or `git reset --hard <hash>` to move the current branch back). Committed work stays in the reflog for weeks (see [The reflog](#the-reflog)); only uncommitted edits that `--hard` overwrote are lost for good.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">`git push` is rejected with "Updates were rejected because the remote contains work that you do not have". What do you do, and what should you not do?</summary>

Someone pushed first, so the two histories have diverged: run `git pull --rebase` (or `git fetch`, look, then merge or rebase), resolve any conflicts, and push again. Do not use `git push --force`, which replaces the remote branch with yours and deletes the commits you had not seen.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Accuracy dropped somewhere in the last 200 commits. About how many test runs does `git bisect` need to find the first bad commit?</summary>

About 8, because each test halves the range and $$2^7 = 128 < 200 \le 256 = 2^8$$, so $$\lceil \log_2 200 \rceil = 8$$. Testing the commits one by one could take up to 200 runs.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is logging `git rev-parse HEAD` alone not enough to reproduce a run started with uncommitted edits?</summary>

The hash names the committed snapshot only; the uncommitted edits are not part of it, so checking out that hash later gives different code. Log `git status --porcelain` to know the run was dirty (the `-dirty` mark of `git describe` misses new files), and either commit before launching or save `git diff HEAD` with the run, after `git add -N` on any new file (see [A research workflow](#a-research-workflow)).

</details>

## Learn more

- [Pro Git](https://git-scm.com/book) by Scott Chacon and Ben Straub, free online: chapters 2 (basics), 3 (branching, including rebasing) and 7.7 ("Reset Demystified", the clearest explanation of the three reset modes).
- [The Missing Semester of Your CS Education, "Version Control and Git"](https://missing.csail.mit.edu/2026/version-control/): Git's data model (blobs, trees, commits, references) first, then the commands, as in this note.
- [Git reference manual](https://git-scm.com/docs): every command's documentation; the same pages are available offline as `git help <command>`, e.g. `git help reset`.
- [gitignore documentation](https://git-scm.com/docs/gitignore): the pattern rules (what `/`, `*`, `**` and `!` mean), and the [github/gitignore](https://github.com/github/gitignore) collection of `.gitignore` templates (the Python one is a good base).
