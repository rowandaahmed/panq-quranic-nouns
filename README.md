# PANQ: noun categories and syntactic roles in the Qur'an

Code and count tables for the paper "PANQ: Morpho-Syntactic Patterns of Qur'anic Nouns: A Corpus-Based Quantitative Analysis" by Rowanda Ahmed and Faisal Alshargi (under revision).

The unit of analysis is one noun stem in MASAQ, paired with the syntactic role annotated on that same stem.

## Data

The MASAQ file is not included. Download `MASAQ.csv` from [Mendeley Data, version 6](https://data.mendeley.com/datasets/9yvrzxktmr/6). The SHA-256 checksum should be

    777d0cc8f24f4c17d07ad83a522056fe7ebd5c83dbbae86161f1fdc95aaca900

The version matters. Versions 1 and 2 of MASAQ share one CSV file, versions 3 and 4 a second, and versions 5 and 6 a third, so versions 1 to 4 may give different counts. Versions 1 to 5 were released under CC BY 4.0 and version 6 under CC BY-NC 3.0.

## Run

    pip install -r requirements.txt
    python panq_rebuild.py MASAQ.csv output
    python panq_figures.py output output

The random seed is fixed. The first script prints the main results and should reproduce the files in `results/`.

## Files in `results/`

| File | Content |
| --- | --- |
| `counts_stem_full.csv` | All 18 noun categories by every role, 27,754 stems |
| `counts_main.csv` | Main table: 13 categories, 21 roles, 27,308 stems |
| `associations_ranked.csv` | All 273 pairs with ratio, intervals, adjusted residual and Holm-corrected p |
| `adjusted_residuals.csv` | Adjusted residuals as a matrix |
| `counts_main_without_divine_name.csv` | Main table without the divine name |
| `counts_word_join_as_submitted.csv` | Word-level join, for comparison only. It credits the roles of attached pronouns to the noun |
| `summary.txt` | Printed output of the first script |

## Credits and licenses

The counts are derived from MASAQ: M. Sawalha, F. Al-Shargi, S. Yagi, A. T. AlShdaifat, B. Hammo, M. Belajeed and L. R. Al-Ogaili, "Morphologically-analyzed and syntactically-annotated Quran dataset", *Data in Brief* 58 (2025), 111211, [doi:10.1016/j.dib.2024.111211](https://doi.org/10.1016/j.dib.2024.111211). MASAQ version 6 is released under [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/), and the tables in `results/` are shared under the same terms. The Qur'an text in MASAQ comes from the [Tanzil Project](https://tanzil.net/docs/).

The code (`panq_rebuild.py`, `panq_figures.py`) is released under the [MIT License](LICENSE). The MIT License does not cover the tables in `results/`.
