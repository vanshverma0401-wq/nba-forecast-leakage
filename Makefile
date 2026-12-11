UV ?= $(if $(wildcard .tools/uv-env/bin/uv),.tools/uv-env/bin/uv,uv)
RUN = "$(UV)" run --locked --no-editable
DRAFT_OUTPUT ?= artifacts/draft-v1
DRAFT_REPORT ?= $(DRAFT_OUTPUT)/report
RENDER_RESULTS ?= $(if $(wildcard artifacts/draft-v1/factorial_by_season.csv),artifacts/draft-v1,results/modern)

.PHONY: test data draft writing-sample manuscript execution-smoke verify-execution execution-package

test:
	$(RUN) python -m pytest -q

data:
	$(RUN) nba-draft acquire --supplementary

draft:
	@if test -e "$(DRAFT_OUTPUT)" || test -e "$(DRAFT_REPORT)"; then \
		printf '%s\n' 'Choose a fresh run directory with DRAFT_OUTPUT=artifacts/execution/<run-name>.'; exit 1; fi
	@mkdir -p "$$(dirname "$(DRAFT_OUTPUT)")"
	@mkdir "$(DRAFT_OUTPUT)"
	$(MAKE) data
	$(RUN) nba-draft prepare --output "$(DRAFT_OUTPUT)"
	$(RUN) nba-draft freeze --output "$(DRAFT_OUTPUT)"
	$(RUN) nba-draft main --output "$(DRAFT_OUTPUT)"
	$(RUN) nba-draft final --output "$(DRAFT_OUTPUT)"
	$(RUN) nba-draft extensions --output "$(DRAFT_OUTPUT)"
	$(RUN) --extra neural nba-draft neural --output "$(DRAFT_OUTPUT)"
	$(RUN) nba-draft results --output "$(DRAFT_OUTPUT)"
	$(RUN) nba-draft report --output "$(DRAFT_OUTPUT)" --report-dir "$(DRAFT_REPORT)"

writing-sample:
	$(RUN) python scripts/render_writing_sample.py --results "$(RENDER_RESULTS)"

manuscript:
	$(RUN) python scripts/render_manuscript.py

execution-smoke:
	$(RUN) python scripts/verify_clean_execution.py --smoke

verify-execution:
	$(RUN) python scripts/verify_clean_execution.py

execution-package:
	$(RUN) python scripts/build_execution_release.py
