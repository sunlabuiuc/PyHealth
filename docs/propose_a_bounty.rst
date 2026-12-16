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

1. **Propose.** Answer three questions in the form. It opens a public GitHub issue, which is where
   everyone works on the bounty together.
2. **Refine.** Maintainers and contributors ask questions on the issue, and you edit your proposal
   until a programmer could start from it.
3. **Accept.** Someone on the approved list comments ``/accept``. A bot gives the bounty its ID and
   adds it to a pull request, and a maintainer reviews and merges that.
4. **Publish.** The `bounty board <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_ updates within
   minutes and `pyhealth.dev <https://pyhealth.dev/bounties.html>`_ overnight. Both link to your issue.
5. **Build and try, in rounds.** A contributor builds a first version on fake data and posts it on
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
knowledge, so use plain language. The form asks three questions, shown here with one worked example.

**What is the problem, and why does it matter?** The clinical reality behind the bounty.

   *Every year, thousands of children in the US are hospitalized with diabetic ketoacidosis (DKA),
   often when they are first diagnosed with type 1 diabetes. We start insulin on a weight-based dose
   and adjust it to the measured glucose. This can take days and is fairly subjective.*

**What would you like built, and how would you know it works?** If you want to improve something,
say how you would measure it. The bounty's description on the board comes from this answer.

   *Something that learns from health records and continuous glucose monitoring to suggest a starting
   insulin plan. It works if fewer glucose values fall below 100 or above 300, and we get there
   sooner.*

**What does your data look like?** The name of each field, what it means and a made-up example, then
one or two complete records in the same form. A table, CSV or JSON is fine. Make the records up from
scratch; don't edit real ones.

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

Contributors will ask for the rest as they need it. It helps to have ready: what is already known and
done today, what isn't known, how you would use the result, and guidelines or papers that explain the
concepts, such as `this overview of DKA <https://www.ncbi.nlm.nih.gov/books/NBK525983/>`_.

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

Accepting Proposals
===================

This part is for the people listed in
`.github/bounty_proposers.yml <https://github.com/sunlabuiuc/PyHealth/blob/master/.github/bounty_proposers.yml>`_.
Only they can add bounties, of any category. To be added to the list, ask a maintainer on your issue
once a proposal of yours has been accepted.

Comment on the issue, starting with the command:

.. list-table::
   :widths: 35 65

   * - ``/accept``
     - Adds the issue as a bounty. Comment it again after the issue changes, to refresh the text.
   * - ``/accept priority: 2``
     - Also sets the priority, from 1 (highest) to 5. It is 3 otherwise.
   * - ``/unaccept``
     - Takes the bounty out again, as long as the pull request hasn't merged.

``/accept`` works on any issue, not only clinical proposals. An issue that didn't come from the form
also needs a category and a summary, each on its own line. ``title:`` is optional:

.. code-block:: text

   /accept
   category: model
   summary: Port the model from this paper, with a MIMIC-IV example.

Accepted bounties wait in one pull request, titled "New bounties", that a maintainer reviews and
merges. The bot rebuilds it on every change, so use the commands rather than editing its branch or
description. If the bot doesn't answer a command within a few minutes, comment it again.
Closing it without merging drops every bounty in it.

You can also add bounties to ``bounty.yaml`` in a pull request of your own. Either way, CI checks that
a pull request that adds a bounty uses a new id, leaves existing bounties unchanged and, for a clinical
bounty, links its issue. It is still up to the maintainer who reviews it to judge the bounty itself.
