package me.cortex.voxy.client.core.diag;

import me.cortex.voxy.common.Logger;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;

/**
 * Writes diagnostic RGBA and Depth PNGs + depth statistics and optional raw float32 dumps.
 */
public final class DiagImageWriter {
    public record DepthStats(float min, float max, double mean, double eq0Pct, double eq1Pct, double midPct, int nanCount) {
        public String toCsvRow(int frameIdx, String name, int w, int h) {
            return String.format(
                    Locale.ROOT,
                    "%d,%s,%d,%d,%.8g,%.8g,%.8g,%.3f,%.3f,%.3f,%d",
                    frameIdx, name, w, h, min, max, mean, eq0Pct, eq1Pct, midPct, nanCount
            );
        }
    }

    private DiagImageWriter() {
    }

    public static void writeRgbaPng(Path path, int width, int height, int[] packedRgba, boolean flipY) {
        try {
            Files.createDirectories(path.getParent());
            BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
            for (int y = 0; y < height; y++) {
                int srcY = flipY ? (height - 1 - y) : y;
                int rowOff = srcY * width;
                for (int x = 0; x < width; x++) {
                    int p = packedRgba[rowOff + x];
                    int r = p & 0xFF;
                    int g = (p >>> 8) & 0xFF;
                    int b = (p >>> 16) & 0xFF;
                    int argb = 0xFF000000 | (r << 16) | (g << 8) | b;
                    img.setRGB(x, y, argb);
                }
            }
            ImageIO.write(img, "png", path.toFile());
        } catch (IOException e) {
            Logger.error("[Voxy/Diag] Failed writing RGBA PNG " + path, e);
        }
    }

    public static DepthStats writeDepthPngAndStats(Path pngPath, Path rawFloatPathOrNull, int width, int height, float[] depth, boolean flipY) {
        int total = width * height;
        float min = Float.POSITIVE_INFINITY;
        float max = Float.NEGATIVE_INFINITY;
        float midMin = Float.POSITIVE_INFINITY;
        float midMax = Float.NEGATIVE_INFINITY;
        double sum = 0.0;
        int eq0 = 0;
        int eq1 = 0;
        int mid = 0;
        int nans = 0;

        for (int i = 0; i < total; i++) {
            float d = depth[i];
            if (Float.isNaN(d) || Float.isInfinite(d)) {
                nans++;
                continue;
            }
            if (d < min) min = d;
            if (d > max) max = d;
            sum += d;
            if (d <= 0.0f) {
                eq0++;
            } else if (d >= 1.0f) {
                eq1++;
            } else {
                mid++;
                if (d < midMin) midMin = d;
                if (d > midMax) midMax = d;
            }
        }

        int valid = Math.max(1, total - nans);
        DepthStats stats = new DepthStats(
                Float.isInfinite(min) ? 0.0f : min,
                Float.isInfinite(max) ? 0.0f : max,
                sum / valid,
                (100.0 * eq0) / total,
                (100.0 * eq1) / total,
                (100.0 * mid) / total,
                nans
        );

        try {
            Files.createDirectories(pngPath.getParent());
            BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);

            // Log-stretched visualization of interior depths so Reverse-Z values near 0.0001..0.5 are all clearly visible
            double logMin = mid > 0 ? Math.log10(Math.max(1e-7, midMin)) : -6.0;
            double logMax = mid > 0 ? Math.log10(Math.max(1e-7, midMax)) : 0.0;
            double logSpan = Math.max(1e-5, logMax - logMin);

            for (int y = 0; y < height; y++) {
                int srcY = flipY ? (height - 1 - y) : y;
                int rowOff = srcY * width;
                for (int x = 0; x < width; x++) {
                    float d = depth[rowOff + x];
                    int argb;
                    if (Float.isNaN(d) || Float.isInfinite(d)) {
                        argb = 0xFFFF00FF; // magenta = NaN/Inf
                    } else if (d <= 0.0f) {
                        argb = 0xFF000000; // black = exact 0.0
                    } else if (d >= 1.0f) {
                        argb = 0xFFFFFFFF; // white = exact 1.0
                    } else {
                        double t = (Math.log10(Math.max(1e-7, d)) - logMin) / logSpan;
                        t = Math.max(0.0, Math.min(1.0, t));
                        argb = turboColor(t);
                    }
                    img.setRGB(x, y, argb);
                }
            }
            ImageIO.write(img, "png", pngPath.toFile());

            if (rawFloatPathOrNull != null) {
                ByteBuffer bb = ByteBuffer.allocate(total * 4).order(ByteOrder.LITTLE_ENDIAN);
                for (int y = 0; y < height; y++) {
                    int srcY = flipY ? (height - 1 - y) : y;
                    int rowOff = srcY * width;
                    for (int x = 0; x < width; x++) {
                        bb.putFloat(depth[rowOff + x]);
                    }
                }
                Files.write(rawFloatPathOrNull, bb.array());
            }
        } catch (IOException e) {
            Logger.error("[Voxy/Diag] Failed writing Depth PNG " + pngPath, e);
        }

        return stats;
    }

    private static int turboColor(double t) {
        // Clean blue -> cyan -> green -> yellow -> red gradient for depth inspection
        int r, g, b;
        if (t < 0.25) {
            double u = t / 0.25;
            r = 0;
            g = (int) (u * 255.0);
            b = 255;
        } else if (t < 0.50) {
            double u = (t - 0.25) / 0.25;
            r = 0;
            g = 255;
            b = (int) ((1.0 - u) * 255.0);
        } else if (t < 0.75) {
            double u = (t - 0.50) / 0.25;
            r = (int) (u * 255.0);
            g = 255;
            b = 0;
        } else {
            double u = (t - 0.75) / 0.25;
            r = 255;
            g = (int) ((1.0 - u) * 255.0);
            b = 0;
        }
        return 0xFF000000 | ((r & 0xFF) << 16) | ((g & 0xFF) << 8) | (b & 0xFF);
    }
}
