TEX := radiant-whitepaper.tex
PDF := radiant-whitepaper.pdf

.PHONY: all pdf clean

all: pdf

pdf: $(PDF)

$(PDF): $(TEX)
	@if command -v tectonic >/dev/null 2>&1; then \
		tectonic -X compile $(TEX); \
	elif command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode $(TEX); \
	elif command -v pdflatex >/dev/null 2>&1; then \
		pdflatex -interaction=nonstopmode $(TEX) && pdflatex -interaction=nonstopmode $(TEX); \
	else \
		echo "Error: install tectonic, latexmk, or pdflatex to build $(PDF)" >&2; \
		exit 1; \
	fi

clean:
	rm -f *.aux *.log *.out *.toc *.fls *.fdb_latexmk *.synctex.gz
