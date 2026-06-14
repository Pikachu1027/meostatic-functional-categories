# From Bodily Consequences to Functional Categories in a Minimal Homeostatic Agent

## Abstract

Adaptive behavior requires agents to regulate bodily variables that may not yet have explicit names. This paper studies how such variables can become usable control categories in a minimal Y-maze homeostatic task. The starting point was a failure mode: recurrent hidden states could contain decodable bodily information while behavior ignored it. We therefore tested whether bodily consequences, rather than supplied labels, can organize action-relevant categories.

Across five experiments and a final audit, accidental successful interactions were converted into affordances by hindsight replay. Unlabeled bodily change vectors were then clustered into functional categories aligned with latent needs. The result survived continuous noisy consequences with side effects, generalized to held-out resource variants with unseen surface features, and could be distilled into small neural manager and worker networks. Interchange intervention showed that behavior followed an injected category rather than the base body state. Variable-K tests recovered environments with three, four, and five deficits. A consequence-noise sweep mapped the failure boundary: held-out success stayed at 1.000 under low noise and declined to 0.448 at the highest noise level.

These results do not show open-ended evolution, consciousness, or end-to-end reinforcement-learning emergence. They provide a controlled existence proof and boundary map for a consequence-based route from homeostatic regulation to functional self-state categories.

## Keywords

adaptive behavior; homeostatic control; embodied cognition; functional categories; affordance learning; hindsight replay; self-state access

## 1. Introduction

An adaptive agent must often act on internal variables that are not directly visible in the external world. It must drink when dehydrated, seek food when energy is low, avoid or repair toxic states, and rest when depleted. In an adaptive-behavior framing, these variables are not merely labels to be predicted. They are part of a regulatory loop linking body, environment, action, and consequence. A young or simple organism may not start with named categories such as "thirst" or "hunger." Instead, it may first encounter regularities in bodily consequence: some contacts reduce dehydration, some reduce energy deficit, some reduce toxin, and some restore fatigue.

This paper asks whether such consequence structure can be made computationally explicit in a minimal homeostatic model. The aim is close to the minimal-model tradition in adaptive behavior: strip away ecological richness in order to isolate a candidate mechanism, then test the mechanism with controls that can fail. The question is not whether a large open-ended ecosystem can be simulated, nor whether an artificial agent has subjective feeling. The question is narrower:

Can unlabeled bodily consequences become functional categories that are then used as a control interface?

This question also has a broader motivation. Many discussions of self-state access assume that an agent has some compact way to act on its own internal condition. The present paper does not try to explain subjective experience, but it does ask how a compact body-related category could first become available for control. In that limited sense, bodily consequence categories may be treated as a functional precursor to self-state access: not a feeling, but a candidate route by which bodily regulation becomes internally usable.

This question grew out of a failure mode. In earlier homeostatic gridworld experiments, recurrent hidden states often contained information about the agent's bodily deficits. Linear probes could decode those deficits, sometimes at high accuracy. Yet behavior remained insensitive to those states. Shuffling or clamping the hidden representation did not reliably change action selection, and long training did not automatically solve the problem. The agent had a readable internal trace, but the trace was not a driver of behavior.

That failure matters because it separates representation from adaptive use. A model can "know" a state in the weak sense that a probe can decode it, while the policy never consults that state as a causal variable. In biological terms, an organism could carry a measurable physiological signal without having a learned route from that signal to adaptive action. To make a body-related state functional, the system needs a connection between internal deficit, action consequence, and future choice.

The present experiments build that connection in stages. First, accidental successful interactions are relabeled after the fact and replayed, allowing a low-level worker to learn affordances such as how to reach and interact with a resource. Second, the relabeling target is no longer a resource name. Instead, the system observes only bodily consequence vectors and clusters them without access to true need labels. Third, the consequence vectors are made noisy and side-effect-bearing, testing whether category discovery depends on unrealistically clean one-hot consequences. Fourth, the system is tested on held-out resource variants whose surface features were not used during discovery, asking whether categories track bodily consequences rather than resource identity. Fifth, the discovered categories are distilled into neural manager and worker networks, testing whether the categories can become a learned control interface rather than a table lookup. Finally, three compact audits test whether the category functions as an interchangeable causal variable, whether K-selection tracks the number of true deficits, and where the mechanism degrades under increasing consequence noise.

The central result is positive but bounded. In this minimal homeostatic agent, consequence categories can be discovered without true need labels and can be used causally for control. However, the result still depends on a controlled task, explicit interaction events, engineered consequence observations, and supervised distillation after category discovery. It should be read as a mechanism-level existence proof for adaptive regulation, not as a claim that natural biological categories or conscious feelings have been recreated.

## 2. Conceptual Frame

### 2.1 From Readable State to Functional Interface

A hidden state is not automatically a control state. A probe can reveal that information is present, but a probe is an external diagnostic. The agent's own policy may ignore the same information. This distinction is central to the project.

We use three increasingly strong criteria:

1. Readability: an external probe can decode an internal or latent variable.
2. Behavioral use: changing or removing that variable changes the agent's behavior.
3. Interface role: the variable mediates between internal state and action in a way that survives appropriate controls.

The present paper is concerned with the third criterion. It asks how a body-related category can become an interface variable: something the agent can use to select an action path.

### 2.2 Bodily Consequences as Category Evidence

Instead of assuming that the agent is given category names, we treat categories as regularities in consequence space. An interaction produces a bodily change vector:

`delta_body = body_after - body_before`

If several interactions reliably reduce the same deficit, they are functionally similar even if their surface identity differs. This gives a simple principle:

Functional categories can be discovered by grouping actions or events that produce similar bodily consequences.

This is weaker than a full theory of biological concept formation, but it captures a plausible primitive mechanism. A minimal agent need not understand "water" as a word or symbol. It only needs to learn that a class of encounters reduces dehydration. In this limited sense, the category-discovery step can be viewed as an information-compression problem: high-dimensional bodily changes are reduced to a smaller set of task-relevant functional categories, echoing the general intuition behind the information bottleneck framework (Tishby et al., 2000).

### 2.3 Why Hindsight Matters

Pure reinforcement learning struggled in previous versions because credit assignment was poor and state-independent shortcuts were often available. Hindsight replay changes the learning problem. When the agent accidentally reaches a useful resource, the episode can be relabeled as evidence for the affordance it actually achieved. This resembles a developmental process: the organism first stumbles into a successful interaction, then later strengthens the mapping from situation and bodily consequence to future action.

In these experiments, hindsight is not treated as magic. A no-replay control is included, and it fails. The question is whether hindsight replay supplies the missing bridge between accidental bodily consequence and reusable control.

### 2.4 Relation to Prior Work

The experiments combine ideas that are usually studied separately in adaptive behavior, developmental robotics, and model interpretability. The adaptive-behavior motivation is the relation between bodily regulation and action: an agent's categories are useful when they organize what can be done to restore or maintain viability. The use of bodily consequences as category evidence is related to Gibson's ecological notion of affordances, where action possibilities are defined relationally between an agent and its environment (Gibson, 1979), and to recent robotic affordance-learning work that treats action consequences as the basis for reusable skills (Yang et al., 2023). The relation is not identity: Gibsonian affordances are usually framed as environment-to-action possibilities, whereas the categories studied here are action-to-body consequence regularities. The shared intuition is functional organization rather than surface similarity.

Hindsight replay supplies the developmental learning mechanism used in the first stage. It follows the goal-relabeling logic of Hindsight Experience Replay, where achieved outcomes are reused as learning targets after the fact (Andrychowicz et al., 2017). In the present setting, the achieved outcome is not treated merely as an external goal. It is evidence about what kind of bodily change an interaction can produce.

The causal audit logic is borrowed from mechanistic interpretability, but it is used here as a tool rather than as the paper's primary framing. Probe accuracy alone does not show that a representation is used by the model itself; this concern appears in control-task probing and amnesic-probing work (Hewitt & Liang, 2019; Elazar et al., 2020). The present paper therefore relies on behavioral controls and interchange interventions rather than readability alone. The interchange audit is in the same methodological family as causal-abstraction work, where a proposed high-level variable is aligned with a model-internal representation and then tested by replacing that variable with the value from a source example (Geiger et al., 2021a, 2021b). Our setting is much simpler than those papers, but the evidential principle is the same: a candidate category should not only be decodable; it should behave like a manipulable causal variable in the model's input-output behavior.

## 3. Task Family and Experimental Design

### 3.1 Y-Maze Homeostatic Task

The task family uses a minimal Y-maze-like environment. The agent has a body state with four latent needs, corresponding to food, water, antidote, and shelter/rest in the internal implementation. The environment contains possible interaction targets. A trial is successful when the agent selects and executes the interaction that improves the currently relevant bodily deficit.

The purpose of the Y-maze is not ecological richness. It is control. The simplified geometry lets us ask whether the agent's internal body state selects the correct functional category, and whether the worker can execute the selected category.

The main fixed baselines include:

- Oracle: receives the correct functional choice.
- Fixed or body-blind policies: choose arms or resources without using body state.
- Skill-blind worker: prevents the worker from using the selected category.
- Body-blind manager: prevents the manager from using body state.
- Shuffled or random category controls: disrupt the discovered category interface.

### 3.2 Experiment 1: Hindsight Affordance Replay

The first experiment tests whether a worker can learn a usable affordance chain from self-generated successful trajectories. A random exploration control does not replay successful outcomes. Two hindsight conditions relabel successful trajectories by the reached resource and train the worker through behavior cloning.

This experiment answers a pragmatic question: can accidental interaction be converted into a reusable low-level skill?

The strongest hindsight condition reached 1.000 mean task success, while random exploration without replay reached 0.000. This showed that the system needed a mechanism for turning accidental success into a callable action routine.

This first experiment is treated as a foundation-stage demonstration and was run with two seeds. The core category-discovery, held-out generalization, neural-interface, and strengthening audits are reported across five seeds.

### 3.3 Experiment 2: Unsupervised Functional Category Discovery

The second experiment removes resource names and true need labels from the category-discovery stage. The system collects interaction experiences and records bodily consequence vectors. It then clusters those consequence vectors and selects the number of clusters by an unsupervised criterion rather than by hard-coding four categories.

Only after clustering do we perform a post-hoc alignment audit against the latent need structure. This separation is important. The latent need labels are used for evaluation, not for training the discovered categories.

The key controls are:

- Action-only clustering: clusters action identity without consequence information.
- Shuffled consequence control: breaks the relation between actions and consequences.
- Random cluster control: assigns arbitrary categories.
- Skill-blind worker and body-blind manager controls: test whether task success depends on both category execution and body-conditioned choice.

Across five seeds, the system selected four categories in every seed, achieved 1.000 post-hoc alignment, and reached 1.000 task success. Controls remained near chance.

### 3.4 Experiment 3: Noisy Consequence Categories

The third experiment tests whether the previous result depends on overly clean consequence vectors. In the noisy version, action consequences are continuous, include noise, and can include side effects on non-target body dimensions. The success criterion is based on the realized bodily improvement rather than a clean resource identity.

This is a stronger test. If functional categories only appear when each interaction produces a perfect one-hot consequence, the mechanism is too artificial. If they persist under noisy side-effect-bearing consequences, the result better supports the idea that categories can arise from statistical regularities in bodily outcomes.

Across five seeds, the noisy consequence experiment again selected four categories in every seed, achieved 1.000 alignment, and reached 1.000 success. The best control fair category score was approximately 0.330, while the main condition remained 1.000.

### 3.5 Experiment 4: Held-Out Resource Generalization

The fourth experiment tests whether consequence categories are merely memorized resource identities. For each functional class, the system observes two surface variants during category discovery and is then evaluated on a held-out third variant with a different randomly generated surface feature vector. The held-out resources are assigned to categories only through their bodily consequence vectors.

The critical controls are surface-only clustering, shuffled consequence assignment, random category assignment, and category-shuffle evaluation. If the mechanism depends on resource appearance or arbitrary category labels, it should fail on held-out variants. If it depends on bodily consequence, the held-out resource should be assigned to the correct functional category despite its new surface identity.

Across five seeds, consequence-based categories assigned held-out resources to the correct functional class with mean accuracy 1.000 and achieved 1.000 held-out task success. Surface-only controls reached 0.203, shuffled-consequence controls reached 0.266, and random-category controls reached 0.390. The random-category control is higher than the surface-only control because random assignment sometimes places a held-out resource into the correct functional bin by chance, whereas surface-only clustering is systematically misled by irrelevant surface features. Shuffling the category interface in the main condition reduced success to 0.307.

### 3.6 Experiment 5: Neural Consequence Interface

The fifth experiment replaces the table-like manager and worker with small neural networks. Category discovery still happens through unsupervised clustering of consequence vectors, but downstream control is learned by a neural manager and neural worker:

- Manager: maps body state to discovered category.
- Worker: maps discovered category and task position to action.

This experiment tests whether the discovered categories can be absorbed into a learned control interface. It does not claim end-to-end emergence, because the clustering step is still explicit and the neural networks are trained after discovery. The narrower claim is that discovered consequence categories can be used by neural modules rather than remaining an external lookup table.

Across five seeds, the neural system selected four categories in every seed, achieved 1.000 alignment, trained both worker and manager to 1.000 final accuracy, and reached 1.000 normal task success. Body input removal or shuffling reduced success to approximately chance, and category shuffling reduced success to 0.000.

### 3.7 Final Strengthening Audit: Interchange, K-Variation, and Degradation

The final audit addresses three concerns raised by the clean main results.

First, category-shuffling can show that the category interface matters, but it can also be interpreted as a destructive perturbation. We therefore perform an interchange intervention. A base body state is paired with the category that would normally be produced by a different source body state. The test asks whether action follows the injected source category rather than the base body state. This audit intentionally tests the category as the designed body-to-action access path; the claim is not that the architecture spontaneously removed all other paths, but that the imposed category path is semantically consistent and behaviorally controlling.

Second, a persistent selected K of four could simply reflect the fact that the base environment contains four latent deficits. To test this, the same unsupervised K-selection procedure is repeated in variants with three, four, and five true deficits.

Third, near-perfect results in the clean setting are not by themselves very informative. We therefore sweep consequence-noise strength and report the degradation curve rather than only the easiest parameter setting. The held-out success reported here uses the same resource-variant generalization logic as the held-out audit, but varies the signal-to-noise ratio of the bodily consequence vectors used for category recovery. The lowest-noise points therefore serve as a continuity check with the held-out resource audit, while the higher-noise points locate where the same generalization mechanism begins to fail.

Across five seeds, interchange followed the injected category with mean accuracy 1.000 and followed the base state with mean accuracy 0.000. Random category injection matched the source category 0.217 of the time (SD 0.126), close to but slightly below the 0.25 chance rate expected in a four-way task. This is expected because random category injection usually drives the worker toward an incorrect functional routine, matching the source only when the injected category happens to coincide with it. K-selection tracked the true number of deficits in all 15 seed-by-condition runs: 3, 4, and 5 respectively. The degradation curve was informative and stable across seeds. Held-out success remained 1.000 (SD 0.000) at noise 0.03 and 0.08, fell to 0.951 (SD 0.012) at noise 0.22, 0.836 (SD 0.013) at noise 0.32, 0.681 (SD 0.028) at noise 0.45, 0.516 (SD 0.027) at noise 0.60, and 0.448 (SD 0.055) at noise 0.80.

## 4. Results

### 4.1 Hindsight Replay Converts Accidental Success into Callable Affordance

The no-replay control failed completely. It did not learn a worker that could reliably execute forced options. By contrast, hindsight behavior cloning reached 0.967 forced-option success and 0.972 task success, and iterative hindsight replay reached 1.000 on both.

This result supports a developmental interpretation. Random exploration alone produced no reusable skill, but successful episodes became useful once the system could relabel them retrospectively and replay them.

### 4.2 Unlabeled Consequence Vectors Recover Functional Categories

In the clean consequence-discovery experiment, the system recovered four categories across all five seeds without being given the true need labels during training or clustering. Post-hoc alignment with the latent need structure was 1.000, and normal task success was 1.000.

Controls are important here. Action-only clustering, shuffled consequences, random clusters, skill-blind workers, and body-blind managers did not match the main condition. This rules out a simple explanation in which any arbitrary four-way partition would work.

### 4.3 Category Discovery Survives Noisy and Side-Effect Consequences

The noisy consequence experiment reproduced the main result under a stronger condition. Consequence vectors were not perfect labels; they were continuous and could include side effects. Even so, the system selected four categories in all five seeds and retained 1.000 task success.

This is the strongest evidence that the category-discovery result is not merely a disguised label experiment. The categories were recoverable from noisy bodily outcome geometry.

### 4.4 Consequence Categories Generalize to Held-Out Resource Identities

The held-out resource experiment addresses a stronger alternative explanation: perhaps the system recovered the known resource identity rather than a functional category. To test this, each functional class had unseen held-out surface variants. Consequence-based assignment generalized perfectly to the held-out resources, while surface-only clustering and shuffled consequence controls remained near chance.

This result supports the interpretation that the category is tied to bodily effect rather than to a memorized resource name or appearance. It does not prove open-ended concept learning, because the held-out resources are still generated within a controlled task family, but it removes a simple surface-identity explanation.

### 4.5 Discovered Categories Can Be Distilled into Neural Control Modules

The neural interface experiment shows that the discovered categories can be learned by small neural modules. In the main neural condition, success was 1.000. Removing body input reduced success to 0.246, shuffling body input reduced success to 0.252, and randomizing the category interface reduced success to approximately chance. Shuffling categories reduced success to 0.000 because the worker received systematically wrong functional commands.

This provides a causal-use audit for adaptive control. The neural system does not merely contain a readable category. It depends on the body input and category interface for successful behavior.

### 4.6 Interchange and Degradation Turn the Toy Setting into a Boundary Map

The final audit strengthens the interpretation of the earlier positive results. Interchange intervention shows that the category can be treated as a source-consistent causal variable: replacing the category changes behavior toward the injected source state, rather than merely damaging performance. This should be interpreted carefully. The architecture gives the category channel a privileged position between body state and action; the audit does not show that this bottleneck appeared by itself. What it shows is that, once the consequence-derived category occupies that access position, its content is semantically aligned with the source bodily state and causally controls behavior. The variable-K audit shows that the selection criterion is not hard-wired to always return four categories. The degradation curve shows that the mechanism has a measurable boundary. It is robust under low-to-moderate consequence noise, but not under sufficiently noisy consequences.

![Figure 1. Consequence-noise degradation curve. Held-out task success remains saturated under low noise and then declines smoothly as bodily-consequence noise increases. Error bars show standard deviation across five seeds.](paper2_figures/figure_degradation_curve_v232.png)

Figure 1 is important because it changes the evidential shape of the paper. The clean toy setting is intentionally simple, but the noise sweep shows that success depends continuously on the reliability of the bodily consequence signal. The task is therefore not only a saturated demonstration; it also provides a measurable failure boundary. Together with the interchange and variable-K audits, this makes the contribution a diagnostic template: establish construction, test causal mediation, test structural recovery, and then locate where the mechanism stops working.

### 4.7 Summary of Main Quantitative Results

| Experiment | Main question | Main positive result | Key control result |
|---|---|---:|---:|
| Hindsight affordance replay | Can accidental success become a callable worker skill? | Iterative hindsight success = 1.000 | No replay success = 0.000 |
| Unlabeled consequence discovery | Can categories be discovered from bodily consequences without true need labels? | Alignment = 1.000; success = 1.000 | Best control fair score = 0.339; blind controls near 0.25 |
| Noisy consequence discovery | Does discovery survive continuous noisy side effects? | Alignment = 1.000; success = 1.000 | Best control fair score = 0.330; blind controls near 0.25 |
| Held-out resource generalization | Do categories track bodily consequences rather than resource surface identity? | Held-out assignment = 1.000; held-out success = 1.000 | surface-only = 0.203; shuffled consequence = 0.266 |
| Neural consequence interface | Can discovered categories be used by neural manager/worker modules? | Neural success = 1.000 | body-zero = 0.246; body-shuffle = 0.252; category-shuffle = 0.000 |
| Strengthening audit | Is the result more than a saturated toy success? | interchange source-following = 1.000; K-selection tracks 3/4/5 | high-noise success falls to 0.448-0.516 |

## 5. Discussion

### 5.1 What Was Added Beyond Earlier Failure Modes

Earlier experiments showed a recurring failure: internal body information could be decoded from hidden states but did not reliably control behavior. The current experiments identify a missing bridge. The bridge is not simply "more training." It is a learning route from bodily consequence to functional category to action.

In human terms, the failed agent was like a person whose body contained signals of thirst but who had no learned habit connecting thirst to seeking water. The successful system is closer to a person who has learned, through repeated bodily outcomes, that certain interactions reduce a certain kind of deficit, and can later choose that interaction when the deficit recurs.

For adaptive behavior, this distinction is important. A physiological variable becomes behaviorally meaningful only when it is embedded in a loop that connects bodily deviation, environmental opportunity, action, and consequence. The experiments isolate one possible computational form of that loop.

### 5.2 Why Consequence Categories Matter

The important shift is from externally named resources to internally meaningful effects. A resource name such as "water" is a surface category. A consequence such as "reduces dehydration" is a functional category. Biological regulation is more naturally tied to the latter. A simple organism does not need to represent the word water; it needs to represent the bodily consequence of contact with a certain environmental affordance.

This gives the project a stronger biological interpretation than experiments that simply assign labels to needs. The categories in the consequence-discovery experiments are not trained from true need names. They are recovered from the structure of bodily change. The held-out resource audit further shows that the category can extend to a new surface variant when its bodily consequence matches the learned functional pattern. The interchange audit adds that the category is not only readable or necessary under ablation; it can be replaced with another valid category and behavior follows the replacement.

### 5.3 From Bodily Categories to Self-State Access

The broader philosophical motivation for this project is that self-access may often operate through compact labels or categories rather than through direct access to the full causal process that produced them. A system may not access "all the reasons" for its current bodily condition. It may instead access a compressed functional state that is good enough for action. The present experiments do not prove that biological feelings are such labels, but they make one part of that idea operational: a body-related category can be defined by its consequences and then tested as an action-guiding interface.

This manuscript therefore moves one step earlier than an explicit compressed-access model. Instead of assuming that a compact self-state code has already been installed, it asks where such a category might come from before it becomes an interface.

The answer suggested by these experiments is: from repeated bodily consequences. A compact self-state category may originate as a cluster of functionally similar bodily effects. Once discovered, it can be used as a manager-level variable for choosing lower-level action routines.

This is a deliberately modest bridge to the philosophy of self-access. The experiments support a route from bodily consequence to functional category to control. They do not establish phenomenal consciousness, and they do not show that qualia, feelings, or biological drives are identical to such categories. What they do provide is a minimal computational model for one way in which functionally meaningful self-state categories could arise before being used as compact internal access variables.

### 5.4 Why This Is Not Yet Open-Ended Evolution

The experiments remain highly controlled. They use a small task family, explicit interaction events, compact bodily state vectors, and engineered evaluation gates. The neural interface experiment uses supervised distillation after unsupervised category discovery. It is not a full end-to-end reinforcement learning system, and it is not a natural ecosystem.

The strongest defensible claim is therefore:

In a controlled homeostatic task, unlabeled bodily consequences can be organized into functional categories, and those discovered categories can be used causally by neural control modules.

The strongest claim we should not make is:

Natural organisms or current language models spontaneously form conscious feelings by this mechanism.

### 5.5 Methodological Contribution

The work contributes a diagnostic template:

1. Separate readable internal traces from behaviorally used interfaces.
2. Test whether accidental successes can be relabeled into affordances.
3. Remove explicit category labels and discover categories from bodily consequences.
4. Stress-test category discovery with noisy side-effect outcomes.
5. Test whether the categories generalize to held-out resource identities.
6. Distill discovered categories into neural control modules.
7. Use body-removal, body-shuffle, category-shuffle, and blind-worker controls to test causal use.
8. Add interchange, variable-K, and degradation audits to distinguish a causal boundary map from a single saturated success point.

This template may be useful for future studies of homeostatic reinforcement learning, developmental robotics, artificial life, and mechanistic interpretability of self-state representations.

## 6. Limitations

First, the task is intentionally small. The result is strong within the task but does not demonstrate ecological validity.

Second, the consequence vectors are engineered and directly observable. Real organisms receive delayed, partial, and noisy interoceptive feedback. The noisy consequence experiment is a first stress test, not a full biological model.

Third, category discovery is explicit. The clustering step is not learned end-to-end by gradient descent. The neural interface experiment shows that discovered categories can be distilled into neural modules, but not that the whole pipeline emerges from unstructured reinforcement learning.

Fourth, the number of latent needs is small. Although the system selected four categories without being told to select exactly four, the underlying environment contains four dominant functional deficits.

Fifth, held-out resource generalization is still narrow. The held-out variants differ in random surface features, not in rich perceptual structure or ecological context.

Sixth, the degradation curve is still parameterized by synthetic Gaussian noise. It is useful as a boundary audit, not as a model of real interoceptive uncertainty.

Seventh, the experiments do not address subjective experience. They concern functional self-state categories and control interfaces.

## 7. Future Work

The next step is to reduce remaining scaffolding. Three directions are especially important.

First, replace explicit clustering with a differentiable or self-organizing category module, then test whether a similar category structure emerges without a separate offline clustering stage.

Second, introduce delayed and ambiguous bodily consequences. Real organisms often experience consequences after time delays, and a single action can have mixed short-term and long-term effects. A related extension is to replace the current synthetic Gaussian consequence noise with more realistic interoceptive uncertainty, including delayed feedback, biased sensors, missing body channels, and context-dependent side effects.

Third, scale from a Y-maze to a richer ecological gridworld while preserving the same audit logic: category discovery must beat state-blind and consequence-shuffled controls, and intervention on the discovered category interface must change behavior.

## 8. Data and Reproducibility

The curated data package for this manuscript is stored in:

`self_state_signaling_mvp/paper2_functional_category_data/`

It contains the result directories for the hindsight affordance replay, unlabeled consequence discovery, noisy consequence discovery, held-out resource generalization, neural consequence interface, and final strengthening audit experiments. Each directory includes gate JSON files, CSV metrics, and a local ledger. A separate data manifest is provided in:

`self_state_signaling_mvp/PAPER2_DATA_MANIFEST.md`

## 9. AI Assistance Disclosure

This project used AI-assisted coding, analysis, and drafting support. AI tools assisted with experiment implementation, result aggregation, manuscript drafting, and internal critique. No AI system is listed as an author. The human author directed the research questions, interpreted the scientific and philosophical significance, verified the reported results against local result files, determined the final claim boundaries, and takes responsibility for the submitted manuscript.

## 10. Statements and Declarations

### 10.1 Ethics

This study used computational simulations only. It did not involve human participants, animal subjects, patient data, or personally identifiable data.

### 10.2 Consent to Participate and Consent to Publish

Not applicable.

### 10.3 Competing Interests

The author declares no competing interests.

### 10.4 Funding

No specific external funding was received for this work.

### 10.5 Data and Code Availability

The curated result files used to support the manuscript are documented in the accompanying data manifest. The archive includes gate JSON files, CSV metric files, experiment ledgers, and local scripts for the reported experiments. The author intends to make the supporting data and scripts available through a public repository or archive associated with the manuscript.

### 10.6 Author Contributions

Ke Cui: conceptualization, methodology, software, formal analysis, investigation, data curation, visualization, writing - original draft, writing - review and editing, and project administration.

## 11. References

Andrychowicz, M., Wolski, F., Ray, A., Schneider, J., Fong, R., Welinder, P., McGrew, B., Tobin, J., Abbeel, P., & Zaremba, W. (2017). Hindsight experience replay. *Advances in Neural Information Processing Systems*. arXiv:1707.01495. https://doi.org/10.48550/arXiv.1707.01495

Elazar, Y., Ravfogel, S., Jacovi, A., & Goldberg, Y. (2020). Amnesic probing: Behavioral explanation with amnesic counterfactuals. arXiv:2006.00995. https://doi.org/10.48550/arXiv.2006.00995

Geiger, A., Lu, H., Icard, T., & Potts, C. (2021a). Causal abstractions of neural networks. *Advances in Neural Information Processing Systems*. arXiv:2106.02997. https://doi.org/10.48550/arXiv.2106.02997

Geiger, A., Wu, Z., Lu, H., Rozner, J., Kreiss, E., Icard, T., Goodman, N. D., & Potts, C. (2021b). Inducing causal structure for interpretable neural networks. arXiv:2112.00826. https://doi.org/10.48550/arXiv.2112.00826

Gibson, J. J. (1979). *The ecological approach to visual perception*. Houghton Mifflin.

Hewitt, J., & Liang, P. (2019). Designing and interpreting probes with control tasks. *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing*, 2733-2743. https://doi.org/10.18653/v1/D19-1275

Tishby, N., Pereira, F. C., & Bialek, W. (2000). The information bottleneck method. arXiv:physics/0004057. https://arxiv.org/abs/physics/0004057

Yang, X., Ji, Z., Wu, J., & Lai, Y.-K. (2023). Recent advances of deep robotic affordance learning: A reinforcement learning perspective. *IEEE Transactions on Cognitive and Developmental Systems, 15*(3). https://doi.org/10.1109/TCDS.2023.3277288
