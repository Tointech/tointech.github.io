---
title: Git on the Command Line
updated: 2027-01-02
order: 2
tags: [tools, git]
aliases: [Git, Branches, Commits]
---
> **Why it matters.** To trust a result, you need to be able to produce it again, and for that you need the same code. Git is a program that keeps every saved version of a project. With it you can find the code that produced a run, try an idea on a *branch* (a separate line of versions) without breaking the version that works, and bring back last Tuesday's code when a change made today lowers the accuracy. Many people know only a few Git commands. The others are easier to learn once you know the three things Git works with: snapshots (saved versions of the whole project), pointers (names that point to a snapshot), and the staging area (the place where you prepare the next snapshot).

**Builds on:** [[The Shell and the Filesystem]] · [[SSH and Remote Servers]] · [[Vim]] · [[Experiments and Statistics]]<br>**Leads to:** [[Job Schedulers and Slurm]] · [[CUDA, Drivers and Python Environments]] · [[PyTorch Essentials]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## How Git stores history

Many people think of Git as a list of changes. It is easier to think of it as a list of saved versions. A project that Git keeps track of is called a **repository**. It is an ordinary folder with a hidden folder `.git` inside, where Git stores all the versions. Three words are used in everything that follows:

- A **commit** is a snapshot of every *tracked* file in the project (every file you have told Git to follow) at one moment. With it Git stores the author, the time, a message, and the ID of its **parent** commit, the snapshot that came before it. A file that did not change is not stored again, so if you change one file in a project of 1,000, the new commit adds one file, not 1,000.
- A **hash** is the name of a commit: 40 characters, each a digit or a letter from a to f, such as `3f9a1c2…`. (It is 64 characters in repositories that use the newer SHA-256 format, the planned default of Git 3.0.) Git computes it from the commit's content and its parent's hash. If you changed one letter in an old commit, its hash would change, so the hash of its child would change, and so on up to the newest commit. That is why a hash always means exactly the same code, and why we will use it to make experiments reproducible. Usually the first 7 characters are enough to name a commit.
- A **branch** is a name that points to one commit, the newest one of a line of work. The first branch is usually called `main`. When you make a new commit on a branch, its parent is the commit the branch pointed to until now, and the name moves forward to the new commit.

Figure 1 contrasts the two ways a version-control system can store history.

<figure class="nb-fig">
<img src="/assets/img/notebook/git-cli-deltas-vs-snapshots.png" alt="Two diagrams of five versions of a project containing files A, B and C, laid out along a time arrow. Top (a): each file has its own chain of changes, delta 1, delta 2, attached only at the versions where it changed. Bottom (b): every version is a column listing all three files; files that did not change since the previous version are drawn with dashed outlines, meaning a link to the stored copy rather than a new one." width="600" loading="lazy">
<figcaption>Figure 1. Two ways to record history. (a) Storing each file as a chain of changes (deltas), the model of older systems such as Subversion: file A is stored once, then only what changed in it, so to rebuild version 5 all its deltas must be applied in order. (b) Git's model: each version is a full snapshot of the project, and a file that did not change (dashed) is not stored again but points to the identical copy already in the database.
<span class="nb-credit">Source: Scott Chacon and Ben Straub, <a href="https://git-scm.com/book/en/v2/Getting-Started-What-is-Git%3F">Pro Git</a> (2nd ed.), Sec. 1.3, Figs. 4 and 5 (stacked). CC BY-NC-SA 3.0.</span></figcaption>
</figure>

Because every commit points to its parent, the commits form a graph: points joined by arrows. Following the arrows always leads to older commits and never back to where you started. Such a graph is called a *directed acyclic graph* (DAG), a name you will meet in Git's documentation. If two commits have the same parent, the history splits into two lines at that point. A *merge* joins two lines again, with a commit that has two parents. **HEAD** is one more pointer: it says which branch you are on now, and so which commit the files in your folder came from. That commit is said to be *checked out*. Figure 2 shows a small history, with a branch `exp-lr` on which someone tries another learning rate.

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
<figcaption>Figure 2. A commit graph. Arrows point from each commit to its parent. <code>main</code> points to D; the branch <code>exp-lr</code> split off after B and points to F; HEAD says we are on <code>exp-lr</code>, so the next commit will become F's child and <code>exp-lr</code> will move to it. A tag is a name that, unlike a branch, does not move when you commit; here <code>paper-v1</code> marks commit C, whose code produced the numbers in a paper.</figcaption>
</figure>

Almost every Git command is one of three things: it makes a new commit, it moves a pointer (a branch or HEAD), or it copies files between a commit and your folder. Some do two of them: `git commit` makes a commit and then moves the branch to it. For each command below, ask which of the three it does.

## Three places your changes live

Between your files and the history there is a middle step, the **staging area** (also called the **index**). It holds what the *next* commit will contain. To *stage* a change means to put it there. A change therefore moves through three places, as Figure 3 shows:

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

The staging area lets you choose what goes into a commit, so that each commit can hold one idea. After a day of work your folder may contain a bug fix, a new data augmentation (a random change to the training images, such as a flip) and some debugging prints. You stage and commit the bug fix alone, then the augmentation, and leave the prints out. If the augmentation turns out to lower the accuracy, you can undo that one commit and the bug fix stays.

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

The commands you will use most are `git status`, `git add` and `git commit`, in that order. Run `git status` before every add and every commit: it tells you which branch you are on, what is staged, what is modified but not staged, and which files Git is not tracking.

```bash
git status                     # where am I, and what changed?
git add train.py               # stage one file
git add src/                   # stage everything changed under src/
git add -p                     # show each block of changed lines (a "hunk") and ask y/n: stage only what belongs together
git commit -m "Fix off-by-one in patch sampler"    # commit what is staged, with a message
git commit                     # without -m: Git opens your editor for a longer message
```

Avoid `git add .` until you have a `.gitignore` file, the list of files Git should leave alone (see [A .gitignore for ML projects](#a-gitignore-for-ml-projects)). It stages everything in the folder, including the 2 GB checkpoint (the saved weights of a model) you forgot was there. `git commit -a` skips the staging step and can leave out too much: it commits every change to files Git already tracks, but never a new file, so if you have just created `losses.py`, it stays out of the commit.

A good commit message has a short first line (about 50 characters) saying what the commit does, written like an order ("Add focal loss", not "added stuff"), then a blank line and, if useful, a paragraph on *why*. What changed can always be read from the files themselves. The reason cannot, so write it down.

## Reading the history and diffs

A *diff* is a list of the lines that differ between two versions. Git prints the removed lines with a `-` in front and the added lines with a `+`. Changing a learning rate, for example, shows up as `-lr = 3e-4` followed by `+lr = 1e-3`.

```bash
git log --oneline                     # one line per commit: short hash and message
git log --oneline --graph --all       # the commit graph of all branches, drawn in text (like Figure 2)
git log -p --follow -- src/model.py   # the changes to one file with the diffs, also before a rename (can miss commits from merged branches)
git show 3f9a1c2                      # one commit: its message and its changes
git blame src/model.py                # who last changed each line, and in which commit
```

`git diff` compares two versions. Which two depends on what you write after it. The first three forms compare the three places of Figure 3 (`HEAD` here means the last commit):

```bash
git diff                  # working tree vs staging area: edits you have NOT staged yet
git diff --staged         # staging area vs last commit: what the next commit will contain
git diff HEAD             # working tree vs last commit: everything since you last committed
git diff main exp-lr      # between two branches (or any two commits)
git diff --stat main      # only a summary: which files changed and by how many lines
```

If you `git add` a file, `git diff` no longer shows its change. The change is still there: the working tree and the staging area now hold the same version, so there is no difference between them to show. `git diff --staged` shows it.

## Branches

Making a branch copies none of your files. Git only writes a small file of 41 bytes: the 40 characters of a hash and a line end. So you can use a new branch for every experiment or feature. Here someone tries focal loss, a loss function that gives more weight to the examples the model gets wrong:

```bash
git switch -c exp-focal-loss     # create a branch at the current commit and move to it
git branch                       # list local branches; * marks the current one
git switch main                  # go back to main: Git rewrites the working tree to main's snapshot
git branch -d exp-focal-loss     # delete a branch that has been merged (-D forces it; the commits may be lost)
```

`git switch` and `git restore` (Git 2.23, 2019) do the two jobs that `git checkout` did alone before: moving between branches and restoring files. You will still see the old command in tutorials: `git checkout -b name` is `git switch -c name`, and `git checkout -- file` is `git restore file`.

Suppose you have edited `train.py` without committing, and you switch to another branch. If `train.py` is the same in both branches, Git leaves your edited file as it is, and the edit comes along. If the two branches have different versions of it, switching would overwrite your edit, so Git refuses. Then either commit the edit or put it aside with `git stash` (below).

**Do not switch branches under a running job.** Python reads your source files when it imports them, and some code is imported late. A module may be loaded only when the first evaluation starts, and the data-loader workers (helper processes that read the training data) may import your code again each time they start. If you `git switch` while a three-day run is in progress, those late imports read the *other* branch's code, and the run becomes a mixture of two versions. To avoid this, use a second working directory for the same repository:

```bash
git worktree add ../my-project-exp exp-focal-loss    # a second folder with exp-focal-loss checked out
cd ../my-project-exp && python train.py ...          # run there; keep editing main in the first folder
git worktree remove ../my-project-exp                # when the experiment is done
```

Two things to know about the second folder. It starts with the tracked files only, so files that Git was told to ignore, such as `data/` and `.env`, are missing there. Give your script the full path of the data, or put a symbolic link to it in the second folder. (For a link, write the `.gitignore` line as `/data`, without the final slash: `/data/` matches only a real folder, so Git would show the link as a new file.) And `git worktree remove` deletes the folder. It refuses if there are modified or untracked files, but it says nothing about ignored ones, so a `checkpoints/` folder listed in `.gitignore` is gone without a warning. Write outputs to a path outside the worktree, or copy them out first.

## Merge and rebase

When an experiment branch works, its commits need to get into `main`. There are two ways, merge and rebase. Both normally give the same files at the end; the history looks different.

**Merge** joins two histories with a new commit that has two parents:

```bash
git switch main
git merge exp-lr            # creates a merge commit whose parents are D and F (Figure 2)
```

If `main` has no new commits since the branch split off, there is nothing to join. In Figure 2, this would be the case if C and D did not exist and `main` still pointed to B. Git then only moves `main` forward from B to F. This is called a **fast-forward**, and no merge commit is made.

**Rebase** takes the changes of your branch's commits and applies them again, one by one, starting from another commit, as if you had started the branch later:

```bash
git switch exp-lr
git rebase main             # E and F are re-created as E' and F' on top of D: a straight line
```

Rebasing makes new commits. E' contains the same change as E, but its parent is D instead of B, and since the hash is computed from the parent's hash too, E' has a new hash. The old E and F are left behind. The history becomes one straight line, which is easier to read, but there is one rule to keep: **never rebase commits that someone else already has**, for example commits you have pushed (uploaded) to a branch that others use.

Suppose a colleague has already downloaded E and F, and you then rebase and push E' and F'. The changes are the same, but for Git these are four different commits. The colleague's copy still holds E and F, so the two histories have *diverged*: each has commits that the other does not have. When they are merged, the history contains E, F, E' and F', every change twice. So rebase only commits that you have not pushed, and use merge for the others.

Figure 4 shows both results for a branch `experiment` that split off at C2 while `master` gained C3. (`master` is the older usual name for `main`.)

<figure class="nb-fig">
<img src="/assets/img/notebook/git-cli-merge-vs-rebase.png" alt="Two commit graphs with commits C0, C1, C2 in a line, then C3 on the master line and C4 on a branch called experiment, both children of C2. Top (a): a new commit C5 has two parents, C3 and C4, and master points to C5. Bottom (b): C4 is greyed out; a new commit C4-prime sits after C3 in a straight line, experiment points to C4-prime and master still points to C3." width="600" loading="lazy">
<figcaption>Figure 4. The same diverged history integrated two ways. (a) Merge: a new commit C5 with two parents, C3 and C4; the fork stays visible in the graph. (b) Rebase: the change of C4 is applied again after C3 as a new commit C4′ with a new hash, giving a straight line. The old C4 (grey) is left behind. <code>master</code> still points to C3; a fast-forward moves it to C4′.
<span class="nb-credit">Source: Scott Chacon and Ben Straub, <a href="https://git-scm.com/book/en/v2/Git-Branching-Rebasing">Pro Git</a> (2nd ed.), Sec. 3.6, Figs. 36 and 37 (stacked). CC BY-NC-SA 3.0.</span></figcaption>
</figure>

**Conflicts.** If the two branches changed the same lines in different ways, Git cannot know which version you want. It stops and writes both into the file. Here you are on `main`, where someone set the learning rate to 3e-4, and you merge `exp-lr`, where it was set to 1e-3:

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

If you get lost, `git merge --abort` or `git rebase --abort` takes you back to your last commit. Commit or stash your own edits before you start the merge. The abort puts the files back as they were in the last commit, so an edit or a new file that you `git add` during the conflict is deleted.

## Working with remotes

A **remote** is another copy of the repository, usually on a website such as GitHub or GitLab. The one you cloned from is named `origin`. Your own copy does not follow the remote by itself. It only remembers what it saw the last time the two were in contact: the name `origin/main` marks the commit that `main` pointed to on the remote at that time. Such a name is called a *remote-tracking branch*. You cannot commit on it; only Git moves it.

```bash
git remote -v                    # which remotes exist, and their URLs
git fetch                        # download new commits; updates origin/main, never touches your files
git log --oneline main..origin/main    # A..B means "in B but not in A": new commits on the remote
git pull                         # fetch, then merge origin/main into your branch
git pull --rebase                # fetch, then rebase your unpushed commits on top instead
git push                         # upload your commits and move the remote branch forward
git push -u origin exp-lr        # first push of a new branch: -u links it to origin/exp-lr, its "upstream", for later pull and push
```

`git pull` is two steps, fetch and merge. You can also do them one at a time, and see what will change before it reaches your files: `git fetch`, then the `git log` line above, then `git merge origin/main`. If both you and the remote have new commits, `git pull` must either merge or rebase, and recent Git versions ask you to choose. With `git config --global pull.ff only`, a pull goes through only when a fast-forward is possible. In every other case it stops, and you decide each time.

If `git push` is rejected with "Updates were rejected because the remote contains work that you do not have", someone (maybe you, from your laptop) pushed first. The two histories have now diverged, so a plain `git pull` stops with an error, both with `pull.ff only` and with Git's default settings. Say how to combine them, then push again:

- `git pull --rebase` puts your unpushed commits after the new ones, in one line;
- `git pull --no-rebase` joins the two with a merge commit.

Do not use `git push --force` to get past the message: it replaces the remote branch with yours and deletes the other commits there. If you really must overwrite (for example after rebasing your own branch), use `git push --force-with-lease`, which refuses if the remote has commits you have not fetched yet.

GitHub no longer accepts account passwords for Git over HTTPS. Use an SSH key ([[SSH and Remote Servers]]) with `git@github.com:...` URLs, or a personal access token: a long random string that you create on the GitHub website and use in place of the password.

## Undoing things, safely

Git can bring back almost anything that was committed, because it keeps the snapshot. It cannot bring back an edit that was never committed, because it has no copy of it. In the table, *safe* means that nothing you wrote is lost, and *destructive* means that uncommitted edits are lost. `HEAD~1` means "the parent of the current commit", and `HEAD~3` goes back three.

| situation | command | what it does |
|---|---|---|
| unstage a file, keep the edits | `git restore --staged f` | safe: the staging area copies f from the last commit |
| throw away edits to a file | `git restore f` | **destructive**: uncommitted edits to f are gone for good |
| fix the last commit's message or add a forgotten file | `git commit --amend` | replaces the last commit by a new one with a new hash; only before pushing |
| undo a commit that is already pushed | `git revert 3f9a1c2` | safe: adds a new commit that takes back the changes of `3f9a1c2` |
| move the branch back, keep changes staged | `git reset --soft HEAD~1` | safe: undoes the commit, changes stay staged |
| move the branch back, keep changes in files | `git reset HEAD~1` | safe: the default, `--mixed` |
| move the branch back and erase all changes | `git reset --hard HEAD~1` | **destructive** for uncommitted work |

The three `reset` modes all move the current branch to another commit. They differ in what else they set back to that commit, the staging area and the files in your folder:

- `--soft` moves only the branch pointer. The staging area and your files keep the newer content, so the changes of the undone commit are staged and ready to be committed again.
- `--mixed` (the default) also resets the staging area. Your files keep the changes, unstaged.
- `--hard` also overwrites your working tree. **Any uncommitted change in any tracked file is deleted without a prompt and cannot be recovered by Git.** Before typing it, run `git status`, and if anything there is worth keeping, `git stash` it or commit it to a temporary branch first.

`git clean -fd` deletes untracked files and folders (things Git never saw, such as new scripts you did not add). That is also unrecoverable. Run `git clean -nd` first: it only lists what would be deleted. Keep the `d`: plain `git clean -n` leaves out the untracked folders that `-fd` will delete.

### The reflog

Suppose you ran `git reset --hard HEAD~3` and realize the three commits were needed. They still exist; only the branch no longer points to them. Git keeps a list of every commit HEAD has pointed to, the **reflog**, and there you can find their hashes:

```bash
git reflog                       # every place HEAD has been, newest first, e.g.  a1b2c3d HEAD@{1}: commit: Add focal loss
git switch -c rescue a1b2c3d     # make a branch at the lost commit: it is back
git reset --hard a1b2c3d         # or move the current branch back to it
```

Git does not keep such commits forever. By default an entry for a commit that can no longer be reached from the branch stays in the reflog for about 30 days, and other entries for 90 days. After that, Git's cleanup (called garbage collection) may delete the commit. So **commit often, even unfinished work**. Something you committed last week can be found again; something you never committed cannot.

### Stashing changes

To *stash* changes is to put them aside without making a commit on your branch:

```bash
git stash                 # save uncommitted changes to tracked files and clean the working tree
git stash -u              # the same, including untracked files
git stash list            # the saved stashes
git stash pop             # re-apply the newest stash and drop it (if it conflicts, it is kept)
```

For example, you are halfway through a change and need to run the clean `main` version to check a number: stash, switch to `main`, run, switch back, pop. `git status` and `git log --oneline` do not remind you of a stash, so it is easy to forget. If you will not come back to the change soon, make a commit on a branch instead.

## A .gitignore for ML projects

Git is made for text files such as code, which are small. Data and model weights are large, and every version you commit stays in the history *forever*. Deleting a 2 GB checkpoint in the next commit does not shrink the repository, because the old commit still contains it, and everyone who clones the project downloads it. Hosting services also enforce limits; GitHub rejects files over 100 MB.

A `.gitignore` file at the top of the repository lists patterns, and Git does not offer to track any new file that matches one of them. `*.pt`, for example, matches every file whose name ends in `.pt`. A starting point for a deep-learning project:

```bash
# .gitignore
# data, outputs and model weights (.pt, .pth, .ckpt, .safetensors) and arrays (.h5, .npy)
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

- **Data**: record where it lives and how it was made (a script, a path on shared storage, a checksum) in the repository, not the data itself. A checksum is a short string computed from a file's content; if it is the same next year, so is the file.
- **Versioned large files**: if you need several versions of the data and not only its path, two tools work together with Git. Git LFS (Large File Storage) keeps the large files in a separate store and puts a small text file that refers to them in the repository. DVC (Data Version Control) does something similar for whole datasets, and also records the steps that produced them.
- **Secrets** (passwords, and API keys such as `WANDB_API_KEY`, the strings that let a program log in to a service for you): keep them in an ignored `.env` file or in environment variables ([[Users, Permissions and Scripts]]). If a secret is ever pushed, treat it as leaked: revoke and replace it *first*. Deleting it in a new commit does not remove it from history, and rewriting history (with a tool such as `git filter-repo`) does not reach the copies other people and services already have.
- **Notebooks**: an `.ipynb` file is a text file that holds the code together with its outputs, images included. If you run a notebook again without changing the code, the file still changes, so the diff is full of output instead of code. Clear outputs before committing, or use a tool such as `nbstripout` to do it automatically.

## A research workflow

With the habits below, the Git history also becomes a record of your experiments.

**One branch per experiment.** Start each idea from `main` with `git switch -c exp/focal-loss`. Commit as you go, with messages that say what you tried. If the idea works, merge it into `main`; if not, leave the branch as a record, or delete it.

**Record the commit in every run.** At the start of training, save the exact commit hash and whether there were uncommitted changes, next to the run's config (its settings, such as the learning rate) and its metrics (its results, such as accuracy):

```bash
git rev-parse HEAD                  # the full hash of the checked-out commit
git rev-parse --short HEAD          # the 7-character version
git describe --always --long --dirty  # e.g. v1.0-3-g3f9a1c2-dirty: 3 commits after tag v1.0, commit 3f9a1c2 (the g means git), tracked files edited
git status --porcelain              # prints nothing if the working tree is clean (easy to test in scripts)
```

A training script can do the same from Python. The function below runs two of these Git commands and returns the hash and whether the working tree has uncommitted changes. Write its result to the run's log or config:

```python
import subprocess

def git_state():
    run = lambda *a: subprocess.check_output(["git", *a], text=True).strip()
    return {"commit": run("rev-parse", "HEAD"),
            "dirty": run("status", "--porcelain") != ""}

print(git_state())   # e.g. {'commit': '3f9a1c2e...', 'dirty': False}
```

A run is called *dirty* if it was started with uncommitted edits. Its hash alone is not enough to reproduce it, because the hash does not include those edits. You can do one of two things:

- **Commit before launching.** A quick work-in-progress commit is fine.
- **Save the edits with the run**: write the output of `git diff HEAD` into the run directory. That diff leaves out files Git has never seen (the `??` lines of `git status --porcelain`), so run `git add -N new_loss.py` on each of them first. It tells Git about the file without staging its content, and the diff then includes it.

Experiment trackers such as Weights & Biases (services that collect the settings and results of your runs) can record the commit automatically. Log it yourself as well, so that the hash is also in the run's own folder.

Months later, `git switch --detach 3f9a1c2` brings back exactly the code of that run. Git then reports a "detached HEAD": HEAD points directly to a commit and not to a branch. You can look around and run the code. If you want to commit, make a branch first with `git switch -c name`; otherwise no branch points to your new commits.

**Tag the commits behind reported results.** When a table goes into a paper, tag the commit:

```bash
git tag -a paper-v1-table2 -m "Numbers in Table 2 of the conference submission"
git push origin paper-v1-table2      # tags are not pushed by plain git push
git tag                              # list tags
```

A reviewer may later ask for one more ablation, a run with one part of the method removed. You can then start from exactly the code of the table, not from today's `main`, which has changed since. The commit alone does not repeat a run. You also need its config and its random seed, the number that fixes the random choices ([[Experiments and Statistics]]).

**Find the commit that broke something.** If validation accuracy was 0.91 three weeks ago and is 0.86 now, and there are forty commits in between, one of the forty caused the drop. `git bisect` finds it without testing them all. It picks a commit in the middle for you to test. If that one is still good, the cause is in the 20 commits after it; if it is bad, the cause is in the first 20. Each test halves what is left: 40, 20, 10, 5, 3, 2, 1. That is six tests instead of up to forty. In general, $$n$$ commits need about $$\lceil \log_2 n \rceil$$ tests, the number of halvings until one is left, rounded up, and $$\lceil \log_2 40 \rceil = 6$$:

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

The test should be quick and give the same result every time (a fixed seed, a small fixed evaluation set). If the accuracy jumps up and down between runs, a good commit may look bad once, and from then on the search looks in the wrong half.

**Keep the server copy in sync through the remote.** Edit on the laptop, commit, push; on the server, `git pull`. Avoid editing the same branch in two places without pushing, and avoid copying code to the server with `scp`: Git then does not know which version ran there. If you do a quick fix on the server, commit it there and push it. Many clusters regularly delete old files from their scratch directory (the large, temporary disk space), and a fix that exists only there would be lost.

## Cheat sheet

The commands from this note in one place. Those marked destructive can lose uncommitted work.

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
| `git rebase main` | apply your unpushed commits again after the newest commit of main |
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

About 8, because each test halves the number of commits that are left, so $$k$$ tests are enough for $$2^k$$ commits. Seven are too few and eight are enough: $$2^7 = 128 < 200 \le 256 = 2^8$$, so $$\lceil \log_2 200 \rceil = 8$$. Testing the commits one by one could take up to 200 runs.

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
