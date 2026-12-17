"""Shared text sizes for the write-up figures.

Every figure is shown at the Google Doc's full text width (451 pt), so a figure that is W inches wide
is scaled by 451 / (72 W). Sizes here are given as the size the reader sees in the Doc and converted
to matplotlib points for a figure of the given (saved, tight) width. Reference: fig5_impossible, whose
box titles appear at about 9 pt and its code at about 7.5 pt."""
DOC_W_PT = 451
DOC = dict(title=9.0,    # panel / model / column titles
           axis=9.0,     # y-axis label
           cat=8.0,      # x category labels, node labels
           legend=8.0,   # legend entries and titles
           tick=7.5,     # y tick numbers, counts inside bars
           sub=7.2)      # secondary lines (subtitles under titles)


def sizes(width_in):
    f = width_in * 72 / DOC_W_PT
    return {k: round(v * f, 1) for k, v in DOC.items()}
