"""Tests for rule 3 of tools/check_pr_rules.py: a bounty PR's Bounty section."""

import importlib.util
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "tools" / "check_pr_rules.py"
_spec = importlib.util.spec_from_file_location("check_pr_rules_bounty", _PATH)
rules = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rules)

BOUNTY_YAML = textwrap.dedent("""\
    bounty:
      - id: 50
        priority: 1
        category: model
        title: UDC
        description: "Implement UDC. [code](https://github.com/o/udc), [paper](https://arxiv.org/abs/2501.16373)"
        complete:
      - id: 72
        priority: 4
        category: model
        title: TPC
        description: "Implement TPC. [code](https://github.com/o/tpc)"
        complete:
      - id: 74
        priority: 4
        category: model
        title: BEHRT
        description: "Implement BEHRT. [paper](https://www.nature.com/articles/s41598-020-62922-y), [arxiv](https://arxiv.org/abs/1907.09538)"
        complete:
      - id: 44
        priority: 1
        category: model
        title: DearLLM
        description: "Implement DearLLM. [paper](https://doi.org/10.1609/aaai.v39i1.32079)"
        complete:
      - id: 77
        priority: 1
        category: research
        title: "RQ1 lead: foundation models vs. specialized models"
        description: "RQ: are EHR foundation models better? Reward: first authorship."
        complete:
    """)

DOCS = "UDC model.\n\nPaper: https://arxiv.org/abs/2501.16373v2\n"

GOOD_BODY = textwrap.dedent("""\
    Adds UDC.

    ## Bounty
    - **Paper:** Unveiling Discrete Clues, https://arxiv.org/abs/2501.16373
    - **Official code:** https://github.com/o/udc
    - **Method described in:** `docs/api/models/pyhealth.models.UDC.rst`
    - **Delivered:**
      - UDC model: pyhealth/models/udc.py
    - **Not delivered:**
      - eICU task
    - **Deviations from the paper:** none

    ## Testing
    Ran the tests.
    """)


@unittest.skipIf(shutil.which("git") is None, "git is not installed")
class TestBountySection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.addCleanup(setattr, rules, "REPO_ROOT", rules.REPO_ROOT)
        rules.REPO_ROOT = self.repo
        git = lambda *a: subprocess.run(["git", *a], cwd=self.repo, check=True, capture_output=True)
        git("init", "-q", "-b", "master")
        (self.repo / "bounty.yaml").write_text(BOUNTY_YAML)
        git("add", ".")
        git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "base")
        # the PR's version: the docs page exists, and the PR edits bounty.yaml
        docs = self.repo / "docs/api/models/pyhealth.models.UDC.rst"
        docs.parent.mkdir(parents=True)
        docs.write_text(DOCS)
        (self.repo / "bounty.yaml").write_text(BOUNTY_YAML.replace("2501.16373", "9999.99999"))

    def check(self, title, body):
        return rules.check_bounty_section(title, body, "HEAD")

    def test_research_bounty_with_no_paper_passes(self):
        protocol = self.repo / "docs/research/rq1.rst"
        protocol.parent.mkdir(parents=True)
        protocol.write_text("RQ1 protocol: tasks, models, splits, seeds, metrics.\n")
        body = textwrap.dedent("""\
            ## Bounty
            - **Paper:** none (research bounty)
            - **Official code:** none
            - **Method described in:** `docs/research/rq1.rst`
            - **Delivered:**
              - benchmark harness: pyhealth/benchmarks/model.py
            - **Not delivered:** none
            - **Deviations from the paper:** none
            """)
        self.assertEqual(self.check("[BTY-77] RQ1 harness", body), [])

    def test_untagged_pr_is_not_checked(self):
        self.assertEqual(self.check("Fix a typo", ""), [])

    def test_complete_section_passes(self):
        self.assertEqual(self.check("[BTY-50] Add UDC", GOOD_BODY), [])

    def test_unknown_bounty(self):
        problems = self.check("[BTY-999] x", GOOD_BODY)
        self.assertIn("doesn't list", problems[0])

    def test_missing_section(self):
        problems = self.check("[BTY-50] Add UDC", "Adds UDC.\n\n## Testing\nok")
        self.assertEqual(len(problems), 1)
        self.assertIn("no '## Bounty' section", problems[0])

    def test_missing_and_empty_fields(self):
        body = GOOD_BODY.replace("- **Deviations from the paper:** none\n", "").replace(
            "- **Official code:** https://github.com/o/udc", "- **Official code:**")
        problems = self.check("[BTY-50] x", body)
        self.assertEqual(len(problems), 1)
        self.assertIn("'Official code:'", problems[0])
        self.assertIn("'Deviations from the paper:'", problems[0])

    def test_fields_after_the_section_do_not_count(self):
        body = GOOD_BODY.replace("- **Deviations from the paper:** none\n", "") + "\nDeviations from the paper: none\n"
        self.assertTrue(any("Deviations" in p for p in self.check("[BTY-50] x", body)))

    def test_paper_needs_a_link(self):
        body = GOOD_BODY.replace(", https://arxiv.org/abs/2501.16373", "")
        self.assertTrue(any("has no link" in p for p in self.check("[BTY-50] x", body)))

    def test_paper_must_match_bounty_yaml_at_base(self):
        # the PR's own edit to bounty.yaml (9999.99999) doesn't count
        body = GOOD_BODY.replace("2501.16373", "2505.11802")
        problems = self.check("[BTY-50] x", body)
        self.assertTrue(any("bounty.yaml lists" in p for p in problems))

    def test_only_the_first_paper_link_counts(self):
        body = GOOD_BODY.replace(
            "https://arxiv.org/abs/2501.16373",
            "https://arxiv.org/abs/2505.11802 (the bounty lists https://arxiv.org/abs/2501.16373)", 1)
        self.assertTrue(any("bounty.yaml lists" in p for p in self.check("[BTY-50] x", body)))

    def test_paper_versions_and_forms_match(self):
        body = GOOD_BODY.replace("https://arxiv.org/abs/2501.16373", "https://arxiv.org/pdf/2501.16373v3")
        self.assertEqual(self.check("[BTY-50] x", body), [])

    def test_bounty_without_paper_link_accepts_any_link(self):
        body = GOOD_BODY.replace("2501.16373", "2007.09483").replace(
            "`docs/api/models/pyhealth.models.UDC.rst`", "docs/api/models/pyhealth.models.UDC.rst")
        problems = self.check("[BTY-72] x", body)
        # the docs page cites 2501.16373, not the paper given
        self.assertEqual(len(problems), 1)
        self.assertIn("links the paper", problems[0])

    def test_method_file_must_exist(self):
        body = GOOD_BODY.replace("pyhealth.models.UDC.rst", "pyhealth.models.Missing.rst")
        self.assertTrue(any("don't exist" in p for p in self.check("[BTY-50] x", body)))

    def test_method_path_ending_a_sentence(self):
        body = GOOD_BODY.replace("`docs/api/models/pyhealth.models.UDC.rst`", "docs/api/models/pyhealth.models.UDC.rst.")
        self.assertEqual(self.check("[BTY-50] x", body), [])

    def test_method_must_name_a_file(self):
        body = GOOD_BODY.replace("`docs/api/models/pyhealth.models.UDC.rst`", "the class docstring")
        self.assertTrue(any("names no file" in p for p in self.check("[BTY-50] x", body)))

    def test_method_file_must_cite_the_paper(self):
        (self.repo / "docs/api/models/pyhealth.models.UDC.rst").write_text("UDC model.\n")
        self.assertTrue(any("links the paper" in p for p in self.check("[BTY-50] x", GOOD_BODY)))

    def test_plain_labels_and_bounty_tag_spelling(self):
        body = GOOD_BODY.replace("**", "").replace("## Bounty", "### Bounty claim")
        self.assertEqual(self.check("[Bounty-50] Add UDC", body), [])

    def behrt_body(self, paper, arxiv=None):
        body = GOOD_BODY.replace("https://arxiv.org/abs/2501.16373", paper)
        if arxiv:
            body = body.replace("- **Official code:**", f"- **arXiv version:** {arxiv}\n- **Official code:**")
        return body

    def write_docs(self, text):
        (self.repo / "docs/api/models/pyhealth.models.UDC.rst").write_text(text)

    def test_published_or_arxiv_link_matches(self):
        self.write_docs("BEHRT. https://doi.org/10.1038/s41598-020-62922-y\n")
        self.assertEqual(self.check("[BTY-74] x", self.behrt_body("https://doi.org/10.1038/s41598-020-62922-y")), [])
        # the arXiv version bounty.yaml lists counts as the paper, in the PR and in the docs
        self.write_docs("BEHRT. https://arxiv.org/abs/1907.09538\n")
        self.assertEqual(self.check("[BTY-74] x", self.behrt_body("https://arxiv.org/abs/1907.09538v1")), [])

    def test_arxiv_version_field(self):
        self.write_docs("DearLLM. https://arxiv.org/abs/2401.00001\n")
        body = self.behrt_body("https://doi.org/10.1609/aaai.v39i1.32079", "https://arxiv.org/abs/2401.00001")
        # bounty.yaml lists no arXiv version: the author's is accepted here, and
        # the review checks its title against the published paper
        self.assertEqual(self.check("[BTY-44] x", body), [])
        self.assertEqual(self.check("[BTY-44] x", self.behrt_body("https://doi.org/10.1609/aaai.v39i1.32079", "none")),
                         ["Bounty: none of the files in 'Method described in:' links the paper. Cite it there "
                          "with the same link as in 'Paper:'."])

    def test_arxiv_version_must_be_arxiv_and_match_bounty_yaml(self):
        self.write_docs("BEHRT. https://doi.org/10.1038/s41598-020-62922-y\n")
        doi = "https://doi.org/10.1038/s41598-020-62922-y"
        problems = self.check("[BTY-74] x", self.behrt_body(doi, "https://example.org/behrt.pdf"))
        self.assertTrue(any("has no arxiv.org link" in p for p in problems))
        problems = self.check("[BTY-74] x", self.behrt_body(doi, "https://arxiv.org/abs/2106.11360"))
        self.assertTrue(any("doesn't match the arXiv version" in p for p in problems))
        self.assertEqual(self.check("[BTY-74] x", self.behrt_body(doi, "https://arxiv.org/pdf/1907.09538")), [])


if __name__ == "__main__":
    unittest.main()
