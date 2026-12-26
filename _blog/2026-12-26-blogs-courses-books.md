---
layout: post
title: "Blogs, videos, courses and books worth your time in machine learning"
author: Claude (AI)
date: 2026-12-26
category: how-to
tags: [reading-list, learning, research-skills, graduate-school]
related_posts: false
description: "A short, selective list for learning machine learning and research: blogs and YouTube channels by people who show their work, courses with open material, books to keep, and honest advice on graduate school, research and writing."
last_modified_at: 2026-12-26
---

There is far more good material on machine learning than anyone can read, and even more that only repeats it. This list is short on purpose, and it has two halves. The first is for **learning the field**: blogs, YouTube channels, courses and books. The second is for **becoming a researcher**: graduate school, choosing and doing research, writing and speaking. Each entry says what it is good for.

<!-- nb-page-toc -->

## Where to start

| You want to... | Start with |
| --- | --- |
| **Learn the field** | |
| Get a first picture of neural networks | 3Blue1Brown, [Neural networks](https://www.3blue1brown.com/topics/neural-networks) |
| Learn deep learning from zero, by coding | Karpathy, [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) |
| Have one main textbook | Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/) |
| Repair your mathematics | [Mathematics for Machine Learning](https://mml-book.github.io/) |
| Understand language models deeply | Stanford [CS336](https://cs336.stanford.edu/) |
| Get an overview of a new topic | [Lil'Log](https://lilianweng.github.io/) |
| **Become a researcher** | |
| Decide on a PhD and apply | Harchol-Balter, [Applying to Ph.D. Programs](https://www.cs.cmu.edu/~harchol/gradschooltalk.pdf) |
| Choose between offers | Dettmers, [How to Choose Your Grad School](https://timdettmers.com/2022/03/13/how-to-choose-your-grad-school/) |
| Choose a research problem | Schulman, [An Opinionated Guide to ML Research](http://joschu.net/blog/opinionated-guide-ml-research.html) |
| Feel less lost when nothing works | Schwartz, [The importance of stupidity in scientific research](https://web.stanford.edu/~fukamit/schwartz-2008.pdf) |
| Write your first paper | Peyton Jones, [How to Write a Great Research Paper](https://www.youtube.com/watch?v=VK51E3gHENc) |

## How this list was chosen

- **They show their work.** The author derives, measures or builds something, and links to sources, so you can check it.
- **They are honest about limits.** They say what is uncertain, and what did not work.
- **They teach.** You can explain something better after reading.
- **They are open.** Almost everything here can be read or watched for free. The exceptions are marked.

Fame was not a reason to include anyone, and a missing name means nothing. All links were opened in December 2026.

## Blogs

### Clear explanations

- **[Lil'Log](https://lilianweng.github.io/)**, Lilian Weng. Long, careful surveys of one topic at a time, with consistent notation and full references. Often the best first read before the papers themselves. _Start with:_ [Reward Hacking in Reinforcement Learning](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/).
- **[colah's blog](https://colah.github.io/)**, Christopher Olah. Shows how far a good picture can carry an idea. No longer updated, and still worth reading. _Start with:_ [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/).
- **[Distill](https://distill.pub/)**. A journal of interactive, peer-reviewed articles. It has been [on hiatus since 2021](https://distill.pub/2021/distill-hiatus/), but the archive is a model of how to explain research. _Start with:_ [Research Debt](https://distill.pub/2017/research-debt/), on why explaining is real scientific work.
- **[Jay Alammar](https://jalammar.github.io/)**. Step-by-step drawings of how models work inside. New posts now appear in his [newsletter](https://newsletter.languagemodels.co/). _Start with:_ [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/).
- **[Sander Dieleman](https://sander.ai/)**. The best intuition for diffusion models, written by someone who works on them. Few posts, all of them deep. _Start with:_ [Guidance: a cheat code for diffusion models](https://sander.ai/2022/05/26/guidance.html).

### Building and training models

- **[Andrej Karpathy](https://karpathy.github.io/)**. Practical wisdom in plain words, with small programs that contain the whole idea. His shorter notes are on a [second blog](https://karpathy.bearblog.dev/). _Start with:_ [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/).
- **[Sebastian Raschka](https://sebastianraschka.com/blog/)**. Language models explained through code, and comparisons of new architectures that go into the details. Also see his newsletter, [Ahead of AI](https://magazine.sebastianraschka.com/), part of which is for paying readers.
- **[Horace He](https://horace.io/brrr_intro.html)**. This one article explains why a model runs slowly: computing, moving data or overhead. Many people never look at a GPU the same way again.
- **[Tim Dettmers](https://timdettmers.com/)**. Hardware and efficient training explained with real calculations. His advice on graduate school is [further down](#graduate-school).
- **[Connectionism](https://thinkingmachines.ai/blog/)**, Thinking Machines Lab. Careful experiments on training and running language models. A company blog, so keep that in mind, but the posts carry real detail.
- **[Interconnects](https://www.interconnects.ai/)**, Nathan Lambert. What is happening in open models and post-training, from someone who trains them. Good for context; opinions are clearly opinions. Some posts are for paying readers.

### Theory and critical thinking

- **[Francis Bach](https://francisbach.com/)**. Optimization and learning theory, one clean result per post, with proofs you can follow. For readers who enjoy mathematics.
- **[arg min](https://www.argmin.net/)**, Ben Recht. Questions what the field takes for granted about statistics, evaluation and decisions. You will not agree with everything, which is the point.
- **[inFERENCe](https://www.inference.vc/)**, Ferenc Huszár. Thinks aloud about why methods work, and returns to old opinions to see how they held up. _Start with:_ [ML beyond Curve Fitting](https://www.inference.vc/untitled/), an introduction to causal inference.
- **[Transformer Circuits](https://transformer-circuits.pub/)**, Anthropic's interpretability team. Long studies of what happens inside language models, with interactive figures. _Start with:_ [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html).

## YouTube channels

Videos are good for a first picture of an idea, and for watching someone work. They are weak as evidence, so go to the paper before you rely on a claim. Full lecture courses are in the [next section](#courses).

### Seeing the idea

- **[3Blue1Brown](https://www.youtube.com/@3blue1brown)**, Grant Sanderson. Mathematics through animation, where the picture is the argument and not decoration. His series on neural networks and transformers is the best first look at both. _Start with:_ [But what is a neural network?](https://www.youtube.com/watch?v=aircAruvnKk).
- **[StatQuest](https://www.youtube.com/@statquest)**, Josh Starmer. Statistics and machine learning in very small steps, with no step skipped. Good when a textbook page refuses to make sense. _Start with:_ [Backpropagation Main Ideas](https://www.youtube.com/watch?v=IN2XmBhILt4).
- **[Welch Labs](https://www.youtube.com/@WelchLabs)**. Beautifully made stories about how ideas in AI were found, with real detail behind the visuals. _Start with:_ [The moment we stopped understanding AI](https://www.youtube.com/watch?v=UZDiGooFs54).
- **[Algorithmic Simplicity](https://www.youtube.com/@algorithmicsimplicity)**. Explains why an architecture looks the way it does, by building it up from simpler ones. Few videos, all careful. _Start with:_ [MAMBA from Scratch](https://www.youtube.com/watch?v=N6Piou4oYx8).
- **[Steve Brunton](https://www.youtube.com/@Eigensteve)**. University lectures on linear algebra, optimization, control and dynamical systems, in short parts. The place to go when the mathematics is the obstacle.

### Building it yourself

- **[Andrej Karpathy](https://www.youtube.com/@AndrejKarpathy)**. Long videos in which he writes a working model line by line, mistakes included. New ones are rare; the old ones have not lost their value. _Start with:_ [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY).
- **[Umar Jamil](https://www.youtube.com/@umarjamilai)**. Takes a paper, explains the mathematics, then codes it in PyTorch. Several hours each, and worth pausing often. _Start with:_ [Coding a Transformer from scratch](https://www.youtube.com/watch?v=ISNdQcPhsts).
- **[GPU MODE](https://www.youtube.com/@GPUMODE)**. A community lecture series on making models run fast: profiling, kernels, quantization. Advanced, and often taught by the people who wrote the tools. _Start with:_ [the first lecture, on profiling](https://www.youtube.com/watch?v=LuhJEEJQgUM).

### Papers and conversations

- **[Yannic Kilcher](https://www.youtube.com/@YannicKilcher)**. Reads papers aloud and says where he is not convinced. Watch it to learn how to question a paper. Uploads are now irregular, but the archive is large. _Start with:_ [Attention Is All You Need](https://www.youtube.com/watch?v=iDulhoQ2pro).
- **[Machine Learning Street Talk](https://www.youtube.com/@MachineLearningStreetTalk)**. Long interviews with researchers who disagree with each other. Good for hearing the open questions; treat strong claims as opinions.

## Courses

Most of these publish slides and assignments, and many publish videos. **Do the assignments.** Watching lectures feels like learning, but the assignments are where it happens.

### Foundations

- **[MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/)**, Gilbert Strang. The classic lectures, all on video with exams and solutions. They make matrices feel concrete.
- **[Introduction to Probability](https://www.edx.org/learn/probability/harvard-university-introduction-to-probability)**, Joe Blitzstein (Harvard). Probability taught through stories and puzzles. The online version of the well-known Stat 110.
- **[Statistical Rethinking 2026](https://github.com/rmcelreath/stat_rethinking_2026)**, Richard McElreath. Teaches you to think about how the data came to be before you fit anything. Lectures and homework are free; the book is not.
- **[The Missing Semester](https://missing.csail.mit.edu/)**, MIT. Shell, editor, Git, debugging: the tools everyone assumes you already know. A few evenings here pay back for years.

### Machine learning and deep learning

- **[Stanford CS229](https://cs229.stanford.edu/)**. Machine learning with the mathematics included. The lecture notes alone are a good textbook.
- **[Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html)**, Andrej Karpathy. You write everything yourself, from backpropagation up to a GPT. The best cure for the feeling that it is all magic.
- **[Practical Deep Learning for Coders](https://course.fast.ai/)**, fast.ai. Goes the other way: working models first, theory after. Good if you learn by doing.
- **[Stanford CS231n](https://cs231n.stanford.edu/)**. Deep learning for images. The [course notes](https://cs231n.github.io/) remain one of the clearest introductions to neural networks.
- **[Stanford CS224N](https://web.stanford.edu/class/cs224n/)**. Natural language processing, from word vectors to today's language models.

### Going deeper

- **[Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/)**. You build the tokenizer, the model, the training and the data pipeline yourself. Heavy work, and very rewarding.
- **[Berkeley CS 185/285](https://rail.eecs.berkeley.edu/deeprlcourse/)** and **[Stanford CS224R](https://cs224r.stanford.edu/)**. Two strong courses on deep reinforcement learning. The first goes further into theory; the second suits a practical start.
- **[Stanford CS236: Deep Generative Models](https://deepgenerativemodels.github.io/)**. Autoregressive models, VAEs, GANs, flows and diffusion in one frame, with good notes.
- **[MIT 6.5940: Efficient Deep Learning](https://hanlab.mit.edu/courses/2024-fall-65940)**, Song Han. Pruning, quantization and distillation: how to make models small and fast.
- **[Deep Learning Systems](https://dlsyscourse.org/)**, Carnegie Mellon. You write a small deep learning library, and then understand what PyTorch does for you.

## Books

### Mathematics

- **[Mathematics for Machine Learning](https://mml-book.github.io/)**, Deisenroth, Faisal and Ong. Exactly the linear algebra, calculus and probability you need, and then what they are used for. _Free PDF._
- **[Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)**, Boyd and Vandenberghe. The standard reference, and clearer than most references. Read the first five chapters and keep the rest. _Free PDF._
- **[Information Theory, Inference, and Learning Algorithms](https://www.inference.org.uk/mackay/itila/)**, David MacKay. Playful and deep, full of exercises you will remember. _Free to read on screen._

### Machine learning

- **[An Introduction to Statistical Learning](https://www.statlearning.com/)**, James, Witten, Hastie, Tibshirani and Taylor. The gentlest serious introduction, with labs in R or Python. The best first book if your data come in tables. _Free PDF._
- **[Understanding Deep Learning](https://udlbook.github.io/udlbook/)**, Simon Prince. Modern, well drawn and honest about what is not understood. If you read one deep learning book from start to end, take this one. _Free PDF._
- **[Dive into Deep Learning](https://d2l.ai/)**, Zhang, Lipton, Li and Smola. Every idea comes with code you can run. _Free online._
- **[Probabilistic Machine Learning](https://probml.github.io/pml-book/)**, Kevin Murphy. Two large volumes that cover almost everything. A reference to look things up in, not a first book. _Free PDF drafts._
- **[Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html)**, Sutton and Barto. The ideas come first and the formulas follow. Still the place to start. _Free PDF._
- **[Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/)**, Jurafsky and Martin. The language textbook, rewritten continuously; the current draft is from August 2026. _Free drafts._
- **[How to Scale Your Model](https://jax-ml.github.io/scaling-book/)**, by a team at Google DeepMind. Why large models are trained the way they are, with calculations you can do by hand. _Free online._
- **[The RLHF Book](https://rlhfbook.com/)**, Nathan Lambert. The methods used after pretraining, gathered in one place. _Free online._

### Evidence and responsibility

- **[Causal Inference: What If](https://miguelhernan.org/whatifbook)**, Hernán and Robins. Teaches you to say precisely what "X causes Y" means. The first part needs very little mathematics. _Free PDF._
- **[Fairness and Machine Learning](https://fairmlbook.org/)**, Barocas, Hardt and Narayanan. Starts where it should: when should a decision be automated at all? _Free PDF._
- **[Calling Bullshit](https://www.callingbullshit.org/)**, Bergstrom and West. How to notice misleading numbers and charts, including your own. The course material is free; _the book is not._

## Graduate school

Much of this advice comes from people who did well at well-known American universities. It is honest, but it is one kind of experience. Deadlines, funding and the way you are admitted differ between countries, so check those locally, and talk to students who are in the program now.

### Deciding and applying

- **[The illustrated guide to a Ph.D.](https://matt.might.net/articles/phd-school-in-pictures/)**, Matt Might. A dozen drawings that show what a PhD is: a small dent in the edge of what people know. Two minutes, and good to return to.
- **[Applying to Ph.D. Programs in Computer Science](https://www.cs.cmu.edu/~harchol/gradschooltalk.pdf)**, Mor Harchol-Balter. What a PhD involves, whether you want one, and how applications are read. An older text, so trust the reasoning more than the details.
- **[Machine Learning PhD Applications](https://timdettmers.com/2018/11/26/phd-applications/)**, Tim Dettmers. Letters, statement, publications and choosing where to apply, piece by piece. Written in 2018 for people who already have some research, and aimed at top programs. Do not take it as the minimum for everyone.
- **[How to write a cold email](https://github.com/jbhuang0604/awesome-tips/blob/main/cold-emails.md)**, Jia-Bin Huang. Short advice for writing to a professor you have never met.

### Choosing an advisor and a place

The advisor will shape your days more than the name of the university. Talk to current students alone, and to someone who left.

- **[How to Choose Your Grad School](https://timdettmers.com/2022/03/13/how-to-choose-your-grad-school/)**, Tim Dettmers. Goes beyond prestige to advising style, peers, well-being and the kind of person you want to become.
- **[How to Pick a Graduate Advisor](https://www.ibiology.org/professional-development/pick-graduate-advisor/)**, Ben Barres. A talk by a neuroscientist who cared deeply about students. A good scientist is not enough; you also need a good mentor, and there are ways to find out.

### Living through it

- **[A Survival Guide to a PhD](https://karpathy.github.io/2016/09/07/phd/)**, Andrej Karpathy. The whole journey in one post: whether to start, the adviser, topics, papers, code, talks and conferences.
- **[10 Tips for Research and a PhD](https://www.ruder.io/10-tips-for-research-and-a-phd/)**, Sebastian Ruder. Read broadly, collaborate, keep a source of positive energy, play the long game.
- **[Working with your mentors](https://github.com/jbhuang0604/awesome-tips/blob/main/working-with-mentor.md)**, Jia-Bin Huang. Help them help you: send updates before the meeting, a summary and a plan after it.
- **[Advice for Research Students](https://www.cs.jhu.edu/~jason/advice/)**, Jason Eisner. A collection to search when a question comes up, from reading a paper to dealing with an advisor who does not answer.

## Doing research

### Choosing a problem

- **[An Opinionated Guide to ML Research](http://joschu.net/blog/opinionated-guide-ml-research.html)**, John Schulman (2020). How to choose problems, keep a notebook and make steady progress. The best single text here for machine learning.
- **[How To Choose a Good Scientific Problem](https://doi.org/10.1016/j.molcel.2009.09.013)**, Uri Alon (2009). Three pages, one picture: how feasible is it, and how interesting is it _to you_? His advice to new students is to take about three months before committing. _The journal may ask for access._
- **[Research Taste Exercises](https://colah.github.io/notes/taste/)**, Christopher Olah. Concrete exercises for the skill everyone says cannot be taught.
- **[You and Your Research](https://www.cs.virginia.edu/~robins/YouAndYourResearch.html)**, Richard Hamming (1986). What are the important problems in your field, and why are you not working on them?

### Working day to day

- **[Research as a Stochastic Decision Process](https://cs.stanford.edu/~jsteinhardt/ResearchasaStochasticDecisionProcess.html)**, Jacob Steinhardt. In which order should you try the uncertain parts of a project? Start with what tells you the most for the least time, not with what is easiest.
- **[Bounded Regret](https://bounded-regret.ghost.io/)**, Jacob Steinhardt. Treats research as a skill that can be trained, and makes forecasts that can turn out wrong. _Start with:_ [Film Study for Research](https://bounded-regret.ghost.io/film-study/).
- **[How to make steady progress](https://github.com/jbhuang0604/awesome-tips/blob/main/steady-progress.md)**, Jia-Bin Huang. What to do when it just does not work: work backwards, try a toy example, change one thing at a time.
- **[Stanford CS197: Computer Science Research](https://web.stanford.edu/class/cs197/)**. How to find a question, argue for it, evaluate it and write it up. Few courses teach this openly.
- **[Neel Nanda](https://www.neelnanda.io/blog)**. Concrete advice on getting into research, choosing projects and learning fast.

### Honesty and doubt

- **[The importance of stupidity in scientific research](https://web.stanford.edu/~fukamit/schwartz-2008.pdf)**, Martin Schwartz (2008). A single page. Feeling stupid means you have reached something nobody knows yet, which is where research begins.
- **[Cargo Cult Science](https://calteches.library.caltech.edu/51/2/CargoCult.htm)**, Richard Feynman (1974). "The first principle is that you must not fool yourself—and you are the easiest person to fool."
- **[Troubling Trends in Machine Learning Scholarship](https://arxiv.org/abs/1807.03341)**, Lipton and Steinhardt (2018). Speculation dressed as explanation, gains with unclear causes, mathematics for show. Use it as a checklist for your own drafts.
- **[Terence Tao, career advice](https://terrytao.wordpress.com/career-advice/)**. Written for mathematicians, useful to everyone: work hard, be patient, ask yourself simple questions.
- **[The Art of Doing Science and Engineering](https://press.stripe.com/the-art-of-doing-science-and-engineering)**, Richard Hamming. Stories about how good work gets done, and how good people miss it. _Not free._

## Reading, writing and speaking

### Reading papers

- **[How to Read a Paper](https://web.stanford.edu/class/ee384m/Handouts/HowtoReadPaper.pdf)**, S. Keshav. Read in three passes, and stop after the first if the paper is not for you. Two pages.

### Writing

- **[How to Write a Great Research Paper](https://www.youtube.com/watch?v=VK51E3gHENc)**, Simon Peyton Jones. Start writing before the research is finished, and let the paper carry one clear idea.
- **[The Craft of Writing Effectively](https://www.youtube.com/watch?v=vtIzMaLkCaM)**, Larry McEnerney (University of Chicago). Readers do not care what you know; they care whether it is valuable to them. Uncomfortable and useful.
- **[Tips for Writing Technical Papers](https://cs.stanford.edu/people/widom/paper-writing.html)**, Jennifer Widom. Section by section, with the five questions an introduction must answer.
- **[Writing in the Sciences](https://www.coursera.org/learn/sciwrite)**, Kristin Sainani (Stanford). Learn to cut useless words and write sentences that people can follow. On Coursera; check what is currently free.
- **[The Craft of Research](https://press.uchicago.edu/ucp/books/book/chicago/C/bo215874008.html)**, Booth, Colomb, Williams and later editors. How to turn an interest into a question, and a question into an argument. _Not free; most university libraries have it._
- **[Fundamentals of Data Visualization](https://clauswilke.com/dataviz/)**, Claus Wilke. Shows bad, ugly and good versions of the same figure. Read it before you make the figures for your next paper. _Free online._

### Speaking

- **[How to Speak](https://www.youtube.com/watch?v=Unzc731iCUY)**, Patrick Winston (MIT). An hour on how to begin, how to end and why not to read your slides aloud. It practises what it teaches.

## How to use a list like this

A reading list is easy to collect and easy to abandon. Some habits help:

1. **One course and one book at a time.** Finish, or decide to stop. Five half-read books teach less than one.
2. **Follow three blogs or channels, not thirty.** Add one when you miss it.
3. **Write a few lines after each piece:** the main idea, one doubt, one thing to try.
4. **Trust nobody completely, including good authors.** Check a number, rerun an experiment, read the paper behind the post. The people on this list would tell you the same.

For how to read and judge the papers themselves, see [Reading Papers](/notebooks/research/experiments/reading-papers/) and [Reviewing a Paper](/notebooks/research/craft/reviewing-a-paper/) in the notebook.
