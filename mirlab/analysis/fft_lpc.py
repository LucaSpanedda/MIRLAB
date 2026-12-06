#!/usr/bin/env python3

from mirlab.analysis import _spectrum

NAME = "FFT + LPC (dB)"
CATEGORY = "Spectral"
# frame_length 0 = the whole selection (or file); > 0 = that many samples at its center
PARAMS = [("frame_length", 0), ("lpc_order", 16), ("channel", 0)]


# FFT of one windowed frame plus its LPC spectral envelope (librosa.lpc, Burg)
def compute(filename, frame_length=0, lpc_order=16, center_time=None, channel=0):
    frame, sr, n_total, fl = _spectrum.load_frame(filename, frame_length, center_time, channel)
    freqs, spectrum, windowed, n_fft = _spectrum.magnitude(frame, sr, fl)
    w, envelope_db = _spectrum.lpc_envelope(windowed, sr, n_fft, lpc_order)
    return freqs, _spectrum.to_db(spectrum), w, envelope_db, sr, n_total, fl


if __name__ == "__main__":
    from bokeh.layouts import column, gridplot
    from mirlab import webplot

    filename, (frame_length, lpc_order, channel) = webplot.parse_args(
        "Usage: python3 -m mirlab.analysis.fft_lpc <audio_file> [frame_length] [lpc_order] [channel] (0 = mix of all channels)", PARAMS)
    freqs, spectrum_db, w, envelope_db, sr, n_total, fl = compute(filename, frame_length, lpc_order, channel=channel)

    title = webplot.title_for(NAME, filename, sr, n_total)
    title = webplot.with_channel(title, filename, channel)
    p1 = webplot.new_figure(height=320, x_range=(0, sr / 2), y_range=(-100, 0), y_axis_label="FFT dB")
    r1 = webplot.spectrum_view(p1, spectrum_db, freqs[1] - freqs[0])
    webplot.readout(p1, r1, [("frequency", "@x{0,0.00} Hz"), ("level", "@y{0.00} dB")])
    # LPC panel shares the frequency axis with the FFT panel
    p2 = webplot.new_figure(height=320, x_range=p1.x_range, y_range=(-100, 0),
                            x_axis_label="Hz", y_axis_label=f"LPC dB (order {lpc_order})")
    r2 = webplot.spectrum_view(p2, envelope_db, w[1] - w[0])
    webplot.readout(p2, r2, [("frequency", "@x{0,0.00} Hz"), ("level", "@y{0.00} dB")])
    webplot.plain_numbers(p1.xaxis, p2.xaxis)
    grid = gridplot([[p1], [p2]], merge_tools=True, toolbar_location="above")
    webplot.show(column(webplot.heading(title), grid, webplot.note(_spectrum.frame_note(fl, n_total, sr, lpc=True))),
                 title=title)
