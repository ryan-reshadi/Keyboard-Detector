# Keyboard Detector

**Project plan · Design stage · No recognition results yet**

The goal is to type a short string on my own disconnected computer keyboard and have the computer display the characters I actually pressed, in order, using the sound of the physical keys. I want to learn PyTorch and the underlying machine learning concepts as I work through the problem.

**The simplest way to check the scope is to compare `HELLO` with `CELLO` at the same tempo.** Only the first key changes. The first character on screen should change with it. A program that receives only the time between presses has exactly the same input in both cases.

The intended demo is a fun experiment for friends. A single word of roughly **5–10 characters** would be enough to make the point. I choose the letters when I type. The application does not get to choose the word in advance.

## 1. Decisions to carry into future sessions

| Question | Decision |
| --- | --- |
| What provides the input? | The natural sounds of presses on the owner's disconnected keyboard. |
| What should the model distinguish? | Individual physical key identities. Detecting that typing happened answers only part of the question. |
| What should appear on screen? | The characters corresponding to those presses, with the original order and repetitions preserved. |
| Does the output have to be a known word? | No. A previously unseen sequence of supported characters is valid. |
| How long does the demonstration need to be? | Roughly 5–10 characters are enough. Output length should follow the input. |
| What is the learning objective? | Understand the mathematics, learn the relevant PyTorch syntax and conventions, and be able to explain and debug the work independently. |
| What has been built in this repository? | At the time of this plan, only this document and Git attributes. There is no trained model, dataset, or verified physical demonstration. |

### Earlier misunderstanding

An earlier exercise measured four gaps between five taps and used a binary decision to reveal `GHOST`. It illustrated classification and threshold selection. It discarded the information needed to distinguish two different keys played at identical times.

Keep that rhythm exercise separate. Its examples, loss curves, microphone checks, and accuracy figures provide **no evidence** about the capability described here. A dictionary of whole words, a timed text animation, or a correct guess from autocomplete would also fail to establish individual key recognition.

### Scope of the implementation guidance

Inferring typed content from ordinary keyboard recordings can expose private text. This plan describes the desired physical experiment, its limitations, and what would count as evidence. It leaves out operational instructions for collecting, reconstructing, or optimizing recovery of real keystrokes from audio.

The implementation work described below covers a local results display, evaluation of supplied strings, reproducible reporting, and an optional PyTorch exercise with synthetic musical sounds. **Completing any of those components leaves physical key recognition unverified.**

## 2. What the system would have to know

There are four different questions behind a convincing demonstration. Keep them separate when explaining progress.

| Question | Example | What a correct answer establishes |
| --- | --- | --- |
| Did an event occur? | One press happened. | Presence of an event. Nothing about its identity follows yet. |
| Which physical key was it? | The key marked `L`. | Identity of a physical control. |
| What was the sequence? | `H`, `E`, `L`, `L`, `O`. | Order and multiplicity, including adjacent repeats. |
| Which characters should be displayed? | `hello` or `HELLO`. | A mapping from key identities to characters under an agreed interpretation. |

### Physical keys and characters

The same physical key can correspond to different characters under different layouts or modifier states. For example, an initial Caps Lock state can change the text without changing which five letter keys were pressed. A disconnected keyboard cannot tell the application its initial software state. [Microsoft explains how key events become characters.](https://learn.microsoft.com/en-us/windows/win32/inputdev/about-keyboard-input)

A useful first convention would be to display uppercase key labels for ordinary letters. In this document, `HELLO` means the five letter keys H, E, L, L, O. It makes no claim about recognizing Shift or Caps Lock. This is a **proposed convention**.

### What remains uncertain

- **Distinguishability.** We have no evidence yet that the sounds of all keys of interest on this particular keyboard are distinguishable. Two different intended outputs can be genuinely ambiguous given the available information.
- **Consistency.** The same physical key need not sound identical every time. The behavior of the owner's keyboard in the intended setting is unknown.
- **Boundaries.** A string can be wrong even when the identified letters are plausible. One missed press removes a character, and one extra event inserts one.
- **Interpretation.** A literal sequence of physical controls and the text remaining after edits are different outputs. For `A, B, Backspace, C`, the literal sequence has four events while an editor might show `AC`.

The project has no measured answers to these questions yet.

## 3. Acceptance examples

The following examples specify desired behavior. They are **unrun**, assume the named letters are supported, and do not prescribe a vocabulary.

| ID | Intended input | Expected result | Failure this would expose |
| --- | --- | --- | --- |
| A1 | `HELLO` and `CELLO` at the same tempo | Each string appears exactly as entered. | Timing alone determines the output. |
| A2 | `STONE` and `NOTES` | Each preserves its own ordering. | The system counted letters or reordered them. |
| A3 | `BOOKS` and `BOOOKS` | Two O's in the first result and three in the second. | Adjacent equal characters were merged. |
| A4 | `XQWZP`, previously unseen as a whole | Exactly `XQWZP`. | A word list or spelling correction controlled the output. |
| A5 | `PLANT` and `PLANET` | Five and six characters respectively. | The display forced a fixed number of characters. |
| A6 | `LEVEL` at two different comfortable tempos | Both results read `LEVEL`. | The output depended on the chosen rhythm. |
| A7 | No intended input | The display remains empty. | The system produced a character without a press. |
| A8 | A character the system cannot resolve | An explicit uncertainty marker under the proposed display convention. | A guess or silent deletion was presented as certainty. |

A single correct short word would be a **demonstration**. A claim about reliability would require a record of attempts, including failures. No minimum accuracy, latency, generalization to other keyboards, or long-form transcription target has been agreed.

## 4. Work plan and evidence

| Level | Deliverable | Evidence sufficient to close this level | Current state |
| --- | --- | --- | --- |
| 0. Scope | The input, output, constraints, and counterexamples above. | A future reader can explain why the old rhythm demo fails A1. | Documented |
| 1. Output semantics | A written choice for the key set, case, edits, unknowns, and display timing. | Each supported case has an unambiguous expected display. | Proposed below |
| 2. Results display | A local view that accepts hand-authored symbol sequences. | Repeated symbols, order, clearing, and uncertainty all survive the display tests. | Planned |
| 3. Evaluation | A scorer and a readable report for supplied reference and prediction pairs. | Hand-calculated examples agree with the scorer, including empty strings. | Reference example below |
| 4. PyTorch learning | An independent exercise explaining multiclass predictions and training. | The learner can trace one example through a batch, loss, gradient update, and evaluation. | Optional, planned |
| 5. Physical feasibility | A truthful answer to whether the intended key identities can be distinguished in the stated setting. | Evidence specific to the physical keyboard. Software fixtures and synthetic tones cannot close this question. | Unverified |
| 6. Demonstration | A short, freely chosen sequence appears as entered. | An actual observed outcome, with the intended string, displayed string, limitations, and failed attempts accounted for. | Unverified |

Levels 2–4 can proceed independently. Level 5 is the central unresolved question. No model architecture has been selected for the physical experiment.

## 5. Implementation guidelines for the display and report

### Proposed defaults

Start with a visible, local application window. Keep its output inside that window. Give the user explicit controls to begin a demonstration, finish it, and clear the result. Avoid background operation, system-wide typing, or sending text to another app. These choices keep an experimental result easy to inspect and discard.

Use two separate views.

1. **Display view.** Show only the observed symbol sequence. Clearly label manually supplied results as examples. Preserve every repeated character. Show an unresolved symbol as `?` if that convention is adopted.
2. **Review view.** Show the expected and displayed strings side by side after the result is final. Include the number of character edits, an exact-match indicator, and the source of the result.

The display should have no access to the expected answer. Otherwise a formatting or autocomplete path could accidentally make the demonstration look more accurate than it is.

### Example record for the review view

This is a hand-written software fixture. The intentionally missing `L` exercises a failure case.

```json
{
  "example_id": "display-001",
  "source": "manual_fixture",
  "reference": "HELLO",
  "displayed": "HELO",
  "case_convention": "uppercase_key_labels",
  "unknown_marker": "?"
}
```

- Store the displayed string exactly as shown. Preserve spaces, repeats, case, and uncertainty markers. Avoid trimming or correcting it before comparison.
- Keep the reference separate until review. Derive metrics from the two strings so stored results cannot contradict the text.
- Label every result by origin. Keep hand-written fixtures, synthetic exercises, and any independently established physical observations in separate reports.
- Use invented, non-sensitive examples. Nothing in the display or scorer needs microphone access, a keyboard hook, a network connection, or persistent storage.

### UI behavior to verify with fixtures

| Starting state | Action | Expected state |
| --- | --- | --- |
| Empty | Supply `B`, `O`, `O`, `K`, `S` one at a time. | The view passes through `BO` and `BOO` before showing `BOOKS`. |
| Empty | Supply `C`, unknown, `T`. | The view shows `C?T` under the proposed convention. |
| `BOOKS` | Finish, then open review. | Review preserves exactly `BOOKS`. |
| Finished | Begin a new example and supply `A`. | Only `A` is present. |
| Any | Clear. | Current text, review text, and prior status disappear. |

## 6. How to measure the output

**Exact string match** is the most relevant measure for a short demonstration. It answers whether the entire result was right. A single wrong character makes that attempt a miss.

**Character error rate (CER)** explains how far off the result was. Count the minimum number of single-character substitutions, deletions, and insertions needed to turn the reference into the displayed result. Divide that count by the number of reference characters.

| Reference | Displayed | Exact | Edits | CER |
| --- | --- | --- | --- | --- |
| `HELLO` | `HELLO` | Yes | 0 | 0% |
| `HELLO` | `CELLO` | No | 1 substitution | 20% |
| `HELLO` | `HELO` | No | 1 deletion | 20% |
| `BOOKS` | `BOOOKS` | No | 1 insertion | 20% |
| `CAT` | `C?T` | No | 1 substitution | 33.3% |
| Empty | `A` | No | 1 insertion | Undefined |

For the first four rows together, exact match is 1/4 and aggregate CER is 3/20, or 15%. Those numbers describe invented examples. For multiple nonempty references, sum edits and divide by total reference characters. Report empty-reference cases separately as unexpected output. A CER above 100% is possible if many characters are inserted.

### Runnable scoring example

This standard-library Python example accepts two strings. It assumes each letter is one character, which is sufficient for the proposed uppercase examples. Each row of the calculation compares one more letter of the reference against every prefix of the displayed string.

```python
def compare(reference: str, displayed: str) -> dict:
    previous = list(range(len(displayed) + 1))
    for i, expected in enumerate(reference, start=1):
        current = [i]
        for j, actual in enumerate(displayed, start=1):
            deletion = previous[j] + 1
            insertion = current[j - 1] + 1
            substitution = previous[j - 1] + int(expected != actual)
            current.append(min(deletion, insertion, substitution))
        previous = current

    edits = previous[-1]
    return {
        "exact": reference == displayed,
        "edits": edits,
        "cer": edits / len(reference) if reference else None,
    }


assert compare("HELLO", "HELLO") == {"exact": True, "edits": 0, "cer": 0.0}
assert compare("HELLO", "CELLO")["edits"] == 1
assert compare("HELLO", "HELO")["cer"] == 0.2
assert compare("BOOKS", "BOOOKS")["edits"] == 1
assert compare("CAT", "C?T")["edits"] == 1
assert compare("", "A") == {"exact": False, "edits": 1, "cer": None}
assert compare("", "") == {"exact": True, "edits": 0, "cer": None}
assert compare("AB", "BA")["edits"] == 2
```

The function returns a minimum total, without claiming which physical event caused an error. For example, a missing `L` in a displayed string could arise from a display bug. The score alone cannot locate the cause.

## 7. PyTorch learning plan

The owner wants to learn the syntax while understanding what the library does mathematically. For each lesson, start with a question, work through a small example by hand, predict the tensor shapes, then write the corresponding code. Explain which object owns the data and which call changes it. Leave room for the learner to implement the concept and ask for a full API reference separately.

### Optional exercise with synthetic chimes

Use three deliberately generated musical chimes called `LOW`, `MID`, and `HIGH`. Each example is already a separate chime. A toy generator supplies a vector of three synthetic intensity readings. No recording, physical keyboard, or live audio is involved. The exercise teaches the difference between recognizing a symbol and choosing an entire output phrase.

The task is to predict one of three chime classes for each example. An ordered list of five examples can contain any combination, including `LOW HIGH HIGH MID LOW`. The exercise supplies the boundaries and assumes one label per example. It cannot establish whether events can be identified in continuous sound.

| Lesson | Concept to explain | PyTorch surface | Check for understanding |
| --- | --- | --- | --- |
| 1. Tensors | What do rows, columns, data types, and devices represent? | `torch.tensor`, `.shape`, `.dtype`, `.device` | Describe a single example and a batch without running the code. |
| 2. Data loading | How does one labeled item become a batch? | `Dataset`, `TensorDataset`, `DataLoader` | Identify which feature row corresponds to each label after shuffling. |
| 3. Objects and parameters | Which values persist between calls? | `nn.Module`, `__init__`, `forward`, `nn.Linear`, `.parameters()` | Distinguish a learned weight from an input or a temporary result. |
| 4. Prediction | How do three class scores describe one example? | `model(x)`, `argmax`, `softmax` | Explain why the class axis matters and why a score is not a guarantee. |
| 5. Loss | How much penalty does the correct class receive? | `nn.CrossEntropyLoss` | Explain why a confident wrong answer costs more than a close call. |
| 6. Learning | Which operation calculates gradients and which changes weights? | `zero_grad()`, `backward()`, `step()` | Trace one weight before and after each call. |
| 7. Evaluation | What changes when learning stops? | `model.eval()`, `torch.no_grad()` | Show that evaluation leaves the parameters unchanged. |
| 8. Persistence | What needs to be preserved for a repeatable result? | `state_dict()`, `load_state_dict()` | Restore the model with the same class order and compare outputs. |

### One example through the exercise

Use a consistent class order of `[LOW, MID, HIGH]` with numeric IDs `[0, 1, 2]`. The following values are illustrative.

| Point in the calculation | Example value | Meaning |
| --- | --- | --- |
| One input | `[0.15, 0.80, 0.05]` | Three synthetic readings. |
| Ground truth | `1` | The generator calls this chime `MID`. |
| Output logits | `[0.0, 2.0, 0.0]` | Three unrestricted scores from the model. |
| Softmax for inspection | `[0.107, 0.787, 0.107]` | Rounded relative scores after normalization. |
| Predicted class | `1` | The largest score belongs to `MID`. |
| Cross-entropy | Approximately `0.240` | The negative natural logarithm of the correct class probability, using unrounded values. |

For a batch of eight examples, the readings have shape `[8, 3]` and floating-point values. The target class IDs have shape `[8]` and type `torch.long`. The model returns `[8, 3]` logits. The two dimensions of size three happen to match because this exercise has three readings and three classes. They serve different purposes.

The model's constructor creates the layers once. Its `forward` method describes the calculation. Calling `model(x)` lets the module handle the call and invoke that calculation. The loss receives the raw logits directly. Applying softmax first would change the input expected by cross-entropy. [PyTorch module tutorial](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html) · [Cross-entropy reference](https://docs.pytorch.org/docs/main/generated/torch.nn.CrossEntropyLoss.html)

### What happens to the exercise data

| Split | What the program does | What the learner may decide |
| --- | --- | --- |
| Training | Forms batches, computes scores and loss, calculates gradients, and updates parameters. | Decide whether the implementation behaves as expected. |
| Validation | Scores separate generated examples without updating parameters. | Compare candidate settings and choose one configuration. |
| Test | Scores a reserved set after the configuration is fixed. | Report how the chosen configuration performed on unseen examples. |

Keep copies of the same generated example in one split. Record the split membership and class mapping. If test results influence a later choice, describe that set as previously seen and reserve fresh examples for the next independent assessment.

### Experiments for the synthetic exercise

1. **Establish a baseline.** Count each class. Report how often always choosing the most frequent training class would be right on validation data. This gives the trained model a meaningful comparison.
2. **Verify one batch.** Inspect a row, its label, the three scores, and the loss. Check for finite values. For a single linear layer with three inputs, three outputs and a bias, account for all nine weights and three biases.
3. **Compare learning curves.** For each epoch, record training and validation loss. Weight each batch mean by its number of examples before averaging. Otherwise a small final batch can distort the result.
4. **Change one decision at a time.** For example, compare two learning rates with the same generated splits and starting weights. State the expected effect before looking at the results. Retain runs that performed poorly.
5. **Inspect the distribution of mistakes.** Make a three-by-three table with true chimes as rows and predicted chimes as columns. Verify that the row totals equal the known counts. Look for a class that gets ignored despite good overall accuracy.
6. **Check a saved result.** Record the generator version, split IDs, seed, device, PyTorch version, class order, and settings. Restore the selected weights and compare the same example before and after loading. Seeds alone do not guarantee identical results across platforms. [PyTorch reproducibility notes](https://docs.pytorch.org/docs/main/notes/randomness.html)

Useful references for these lessons include the official [data loading tutorial](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html), [optimization walkthrough](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html), and [saving and loading guide](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html).

## 8. Proposed project organization

These are possible future files. Only this README is part of the current documentation change.

```text
README.md                   Project intent, decisions, examples, and evidence
display/                    Local rendering of supplied symbols
evaluation/                 String comparison and summary reports
tests/                      Hand-written fixtures and expected results
exercises/chimes/           Optional independent PyTorch lessons
```

Keep the display and scorer small enough to test without loading a model. Keep exercise dependencies inside the exercise. Avoid hardcoding acceptance words in the display, using expected text to repair a result, or presenting a simulated result as physical evidence.

### Suggested progress entry

| Field | What to record |
| --- | --- |
| Date and scope | Which level changed and which question the work addressed. |
| Source | Hand-written fixture, generated chime exercise, or independently established observation. |
| Expected behavior | The result predicted before the check. |
| Observed behavior | Actual output, counts, failures, and any uncertainty. |
| Evidence | Relevant test name, report, or local artifact. Avoid private content. |
| Remaining gap | What the check did not establish. |
| Next decision | One concrete choice and what evidence would resolve it. |

## 9. Open decisions and next session

The owner has left these decisions open. Each starting point is a suggestion.

| Decision | Suggested starting point | Why it matters |
| --- | --- | --- |
| Supported characters | Ordinary letter labels, with the actual subset left open. | An unsupported character and a wrong supported character are different failures. |
| Case and layout | Use uppercase labels in examples. Agree on the physical layout before claiming character support. | Letter identity does not determine capitalization. |
| Editing and simultaneous presses | Leave modifiers, chords, held keys, and Backspace outside the first demonstration. | These introduce additional state and interpretation. |
| Output destination | A local window with explicit start, finish, and clear controls. | A wrong result remains visible and reversible. |
| Output timing | A completed result is sufficient for the proposed first display. Live character updates remain open. | The owner has not specified a latency target. |
| Uncertainty | Display `?` and count it as an error against an expected letter. | Hiding unknowns makes the result look more reliable than it is. |
| Success threshold | Report exact strings, edits, and number of attempts. | A personal demonstration and a quantitative accuracy claim need different evidence. |

### Where to resume

For work on the application interface, begin with the hand-written display fixtures and the string scorer. For a PyTorch lesson, trace the optional synthetic chime example from one tensor through a batch and explain every dimension. Keep the central question about physical key identity explicitly unresolved.

**Each displayed character must depend on which physical key was pressed.** Preserve that requirement even when a proposed exercise addresses only one concept. Identify what the exercise proves, what remains open, and whether the owner has actually agreed to a change in scope.
