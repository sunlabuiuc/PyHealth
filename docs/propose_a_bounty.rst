.. _propose_a_bounty:

================
Propose a Bounty
================

Do you have a clinical question that needs code? Pose it as a bounty, and volunteers from the
PyHealth community can build it with you. You don't need to write any code yourself.

`Open the proposal form <https://github.com/sunlabuiuc/PyHealth/issues/new?template=clinical_bounty.yml>`_
(you need a free GitHub account).

How It Works
============

1. **Propose.** Fill in the form. It opens a public GitHub issue, which is where everyone works on
   the bounty together.
2. **Refine.** Maintainers and contributors ask questions on the issue, and you edit your proposal
   until a programmer could start from it. A maintainer then accepts it, or says why it isn't a fit.
3. **Publish.** Someone on the approved list adds it to the
   `bounty board <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_ by pull request, linking your
   issue, and a maintainer reviews that pull request.
4. **Build and try, in rounds.** A contributor builds a first version on fake data and posts it on
   the issue. You try it, say what is wrong or missing, and they improve it. Expect several rounds.

Keep questions and decisions on the issue, so people can reply in their own time and newcomers can
catch up.

Fake Data
=========

Contributors never see your real data, so the bounty runs on fake data:

- **You** describe your files in a data dictionary, and make up one or two complete example records.
- **Contributors** generate as many more fake records as they need, in the same form, and test
  their code on them.
- **When you try the code on your own data**, describe what happened in words, or reproduce the
  problem with a made-up record.

.. warning::

   The issue is public. Never post real patient data in it, including de-identified records,
   screenshots or error messages that contain patient values.

Writing Your Proposal
=====================

You are writing for volunteers from the technical community, many of whom have little clinical
knowledge, so use plain language. The form has these sections, shown here with one worked example.

**The Problem.** The clinical reality behind the bounty, in one factual and compelling sentence.

   *Every year, thousands of children in the US are hospitalized with diabetic ketoacidosis (DKA).*

**The Known.** The background a reader needs.

   *DKA occurs in patients with type 1 diabetes, who must take insulin, by injection or a pump, to
   regulate their blood glucose. When glucose gets too high it can lead to DKA, a life-threatening
   complication with high glucose, acidosis and dehydration. Children are often diagnosed with type 1
   diabetes when they first arrive at the hospital in DKA.*

**The Unknown.** What we don't know today, and why it matters.

   *We don't always know the right insulin dose for a newly diagnosed child. We start with a
   weight-based protocol and adjust it to the measured glucose. This can take days, is fairly
   subjective, and often continues after discharge.*

**The Need.** A question, a goal or a tentative solution. If you want to improve something, say how
you would measure it.

   *Can we develop an insulin regimen for a new patient that controls glucose better (fewer values
   below 100 or above 300) and gets there sooner?*

**The Request.** What you want contributors to build.

   *Something that learns from electronic health records and continuous glucose monitoring to inform
   the initial insulin regimen.*

**The Result.** The ideal outcome, and how you would use it.

   *The insights help us design a new way to set the initial regimen, which we can then study and
   validate prospectively.*

**The Concepts.** Relevant clinical concepts, guidelines and papers, with links.

   *An overview of DKA:* https://www.ncbi.nlm.nih.gov/books/NBK525983/

**The Data.** A data dictionary that matches the form of your files: the name of each field, its
type or format, what it means, and a made-up example.

.. list-table::
   :header-rows: 1
   :widths: 18 20 37 25

   * - Field
     - Type
     - Description
     - Made-up example
   * - ``patient_id``
     - String
     - Study identifier
     - ``"SYNTH_001"``
   * - ``birth_year_month``
     - String, YYYYMM
     - Birth year and month
     - ``"201105"``
   * - ``visits``
     - Object keyed by start time
     - One entry per visit
     - see below
   * - ``visits.*.dx``
     - List of [system, code, description]
     - Diagnoses recorded at the visit
     - ``["ICD10", "E10.9", "Type 1 diabetes"]``
   * - ``visits.*.labs``
     - List of [name, value, unit]
     - Lab results from the visit
     - ``["Glucose", 412, "mg/dL"]``

**Fake data.** One or two complete records in the same form, made up from scratch rather than edited
from real ones.

.. code-block:: json

   {
     "patient_id": "SYNTH_001",
     "birth_year_month": "201105",
     "visits": {
       "2024-03-15T09:30:00": {
         "dx": [["ICD10", "E10.9", "Type 1 diabetes"]],
         "labs": [["Glucose", 412, "mg/dL"], ["Hemoglobin A1c", 11.2, "%"]]
       }
     }
   }

Bounties produce research code. It isn't a medical device, and it needs its own validation before
anyone uses it in care.

For Contributors
================

Clinical bounties are in the *Clinical* category of the bounty board.

- Read the linked issue and ask your questions there before you start.
- Claim the bounty by opening a pull request titled ``[BTY-<id>] ...`` (a draft is fine), and link it
  on the issue.
- Include the script that generates your fake data, so the proposer and the tests can run your code.
- Share early versions on the issue. The proposer's feedback decides what comes next.

See :doc:`how_to_contribute` for what every pull request needs.

.. _add_a_bounty:

Adding a Bounty by Pull Request
===============================

Only people listed in
`.github/bounty_proposers.yml <https://github.com/sunlabuiuc/PyHealth/blob/master/.github/bounty_proposers.yml>`_
can add bounties, of any category, to ``bounty.yaml``. To be added to the list, ask a maintainer on your issue once
a proposal of yours has been accepted. If you'd rather not open pull requests, someone on the list will
add your bounty for you.

.. code-block:: yaml

   - id: 200            # the next free id
     priority: 3        # 1 (highest) to 5; the reviewing maintainer may change it
     category: clinical
     title: Initial insulin regimen for new type 1 diabetes
     description: "One or two sentences on what to build. [brief and discussion](https://github.com/sunlabuiuc/PyHealth/issues/<number>)"
     complete: ~

CI checks that you are on the list, that the id is new, that no existing bounty changed, and that a
clinical bounty links its issue. A maintainer then reviews the pull request before it merges.
