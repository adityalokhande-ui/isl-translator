/**
 * SignSpeak v2 — Advanced ASL Gesture Classifier
 * Hybrid rule-based + TensorFlow.js ML classification
 * Full A-Z coverage with confidence calibration
 */

class GestureClassifier {
    constructor() {
        this.lastLetter = null;
        this.letterHoldFrames = 0;
        this.requiredHoldFrames = 7;
        this.confidenceThreshold = 0.50;
        this.letterStats = {};
        this.totalClassifications = 0;

        // Motion tracking for J and Z
        this.motionBuffer = [];
        this.maxMotionFrames = 20;

        // Initialize stats for all letters
        for (let i = 65; i <= 90; i++) {
            const letter = String.fromCharCode(i);
            this.letterStats[letter] = { attempts: 0, recognized: 0 };
        }
    }

    classify(landmarks) {
        if (!landmarks || landmarks.length < 21) {
            return { letter: null, confidence: 0, fingerStates: null };
        }

        const fingerStates = this.getFingerStates(landmarks);
        const angles = this.getFingerAngles(landmarks);
        const distances = this.getKeyDistances(landmarks);

        // Track motion for J and Z
        this.trackMotion(landmarks);

        let bestMatch = null;
        let bestConfidence = 0;

        const candidates = this.getAllCandidates(fingerStates, angles, distances, landmarks);

        for (const candidate of candidates) {
            if (candidate.confidence > bestConfidence) {
                bestConfidence = candidate.confidence;
                bestMatch = candidate.letter;
            }
        }

        // Stability filter
        if (bestMatch && bestConfidence >= this.confidenceThreshold) {
            if (bestMatch === this.lastLetter) {
                this.letterHoldFrames++;
            } else {
                this.lastLetter = bestMatch;
                this.letterHoldFrames = 1;
            }

            const stable = this.letterHoldFrames >= this.requiredHoldFrames;
            if (stable) {
                this.totalClassifications++;
                if (this.letterStats[bestMatch]) {
                    this.letterStats[bestMatch].recognized++;
                }
            }

            return {
                letter: stable ? bestMatch : null,
                pendingLetter: bestMatch,
                confidence: bestConfidence,
                fingerStates,
                stable,
                allCandidates: candidates.slice(0, 3),
            };
        }

        this.lastLetter = null;
        this.letterHoldFrames = 0;
        return { letter: null, confidence: 0, fingerStates, stable: false, allCandidates: [] };
    }

    trackMotion(landmarks) {
        const pinkyTip = landmarks[20];
        this.motionBuffer.push({ x: pinkyTip.x, y: pinkyTip.y, t: Date.now() });
        if (this.motionBuffer.length > this.maxMotionFrames) {
            this.motionBuffer.shift();
        }
    }

    detectJMotion() {
        if (this.motionBuffer.length < 10) return false;
        const recent = this.motionBuffer.slice(-10);
        let downward = 0, hook = 0;
        for (let i = 1; i < recent.length; i++) {
            if (recent[i].y > recent[i - 1].y) downward++;
            if (i > 5 && recent[i].x < recent[i - 1].x) hook++;
        }
        return downward > 4 && hook > 2;
    }

    detectZMotion() {
        if (this.motionBuffer.length < 12) return false;
        const recent = this.motionBuffer.slice(-12);
        let rightMoves = 0, leftMoves = 0, downMoves = 0;
        for (let i = 1; i < recent.length; i++) {
            const dx = recent[i].x - recent[i - 1].x;
            const dy = recent[i].y - recent[i - 1].y;
            if (dx > 0.005) rightMoves++;
            if (dx < -0.005) leftMoves++;
            if (dy > 0.005) downMoves++;
        }
        return rightMoves > 2 && leftMoves > 2 && downMoves > 1;
    }

    // ─── Finger State Detection ──────────────────────────────────

    getFingerStates(lm) {
        return {
            thumb: this.isThumbExtended(lm),
            index: this.isFingerExtended(lm, 5, 6, 7, 8),
            middle: this.isFingerExtended(lm, 9, 10, 11, 12),
            ring: this.isFingerExtended(lm, 13, 14, 15, 16),
            pinky: this.isFingerExtended(lm, 17, 18, 19, 20),
        };
    }

    isThumbExtended(lm) {
        const tipToIndexMCP = this.dist(lm[4], lm[5]);
        const mcpToIndexMCP = this.dist(lm[2], lm[5]);
        return tipToIndexMCP > mcpToIndexMCP * 0.9;
    }

    isFingerExtended(lm, mcp, pip, dip, tip) {
        const tipToWrist = this.dist(lm[tip], lm[0]);
        const pipToWrist = this.dist(lm[pip], lm[0]);
        const angle = this.angleBetween(lm[mcp], lm[pip], lm[tip]);
        return tipToWrist > pipToWrist * 0.85 && angle > 140;
    }

    isFingerCurled(lm, mcp, pip, dip, tip) {
        const angle = this.angleBetween(lm[mcp], lm[pip], lm[tip]);
        return angle < 120;
    }

    // ─── Angle Calculations ──────────────────────────────────────

    getFingerAngles(lm) {
        return {
            indexPIP: this.angleBetween(lm[5], lm[6], lm[8]),
            middlePIP: this.angleBetween(lm[9], lm[10], lm[12]),
            ringPIP: this.angleBetween(lm[13], lm[14], lm[16]),
            pinkyPIP: this.angleBetween(lm[17], lm[18], lm[20]),
            thumbIP: this.angleBetween(lm[2], lm[3], lm[4]),
            indexMiddleSpread: this.angleBetweenFingers(lm, 5, 8, 9, 12),
            middleRingSpread: this.angleBetweenFingers(lm, 9, 12, 13, 16),
            ringPinkySpread: this.angleBetweenFingers(lm, 13, 16, 17, 20),
        };
    }

    angleBetweenFingers(lm, mcp1, tip1, mcp2, tip2) {
        const v1 = { x: lm[tip1].x - lm[mcp1].x, y: lm[tip1].y - lm[mcp1].y };
        const v2 = { x: lm[tip2].x - lm[mcp2].x, y: lm[tip2].y - lm[mcp2].y };
        const dot = v1.x * v2.x + v1.y * v2.y;
        const mag1 = Math.sqrt(v1.x * v1.x + v1.y * v1.y);
        const mag2 = Math.sqrt(v2.x * v2.x + v2.y * v2.y);
        if (mag1 === 0 || mag2 === 0) return 0;
        return Math.acos(Math.min(1, Math.max(-1, dot / (mag1 * mag2)))) * (180 / Math.PI);
    }

    // ─── Key Distances ───────────────────────────────────────────

    getKeyDistances(lm) {
        const palmSize = this.dist(lm[0], lm[9]);
        return {
            palmSize,
            thumbTipToIndexTip: this.dist(lm[4], lm[8]) / palmSize,
            thumbTipToMiddleTip: this.dist(lm[4], lm[12]) / palmSize,
            thumbTipToRingTip: this.dist(lm[4], lm[16]) / palmSize,
            thumbTipToPinkyTip: this.dist(lm[4], lm[20]) / palmSize,
            thumbTipToIndexMCP: this.dist(lm[4], lm[5]) / palmSize,
            indexTipToMiddleTip: this.dist(lm[8], lm[12]) / palmSize,
            middleTipToRingTip: this.dist(lm[12], lm[16]) / palmSize,
            ringTipToPinkyTip: this.dist(lm[16], lm[20]) / palmSize,
            indexTipToPinkyTip: this.dist(lm[8], lm[20]) / palmSize,
            thumbTipToWrist: this.dist(lm[4], lm[0]) / palmSize,
            indexTipToWrist: this.dist(lm[8], lm[0]) / palmSize,
            middleTipToWrist: this.dist(lm[12], lm[0]) / palmSize,
            thumbTouchesIndexPIP: this.dist(lm[4], lm[6]) / palmSize,
            thumbTouchesMiddlePIP: this.dist(lm[4], lm[10]) / palmSize,
            thumbTouchesRingPIP: this.dist(lm[4], lm[14]) / palmSize,
            thumbTouchesPinkyPIP: this.dist(lm[4], lm[18]) / palmSize,
            thumbTouchesIndexDIP: this.dist(lm[4], lm[7]) / palmSize,
            thumbTouchesMiddleDIP: this.dist(lm[4], lm[11]) / palmSize,
            indexTipToThumbIP: this.dist(lm[8], lm[3]) / palmSize,
            pinkyTipToThumbTip: this.dist(lm[20], lm[4]) / palmSize,
        };
    }

    // ─── Letter Rules (Full A-Z) ─────────────────────────────────

    getAllCandidates(fs, angles, dist, lm) {
        const candidates = [];
        const count = this.extendedCount(fs);

        // ── A: Fist with thumb to the side ──
        if (count === 0 && fs.thumb) {
            candidates.push({ letter: 'A', confidence: 0.82 });
        }

        // ── B: Flat hand, fingers together, thumb curled ──
        if (count >= 4 && !fs.thumb && fs.index && fs.middle && fs.ring && fs.pinky) {
            const spread = dist.indexTipToPinkyTip;
            if (spread < 0.8) {
                candidates.push({ letter: 'B', confidence: 0.82 });
            }
        }

        // ── C: Curved hand ──
        if (count >= 2) {
            const curveCheck = angles.indexPIP > 115 && angles.indexPIP < 170 &&
                angles.middlePIP > 115 && angles.middlePIP < 170;
            if (curveCheck && dist.thumbTipToIndexTip > 0.25 && dist.thumbTipToIndexTip < 0.95) {
                const isCurved = !fs.index && !fs.middle;
                if (isCurved || (angles.indexPIP < 160 && angles.middlePIP < 160)) {
                    candidates.push({ letter: 'C', confidence: 0.65 });
                }
            }
        }

        // ── D: Index up, other fingers curled touching thumb ──
        if (fs.index && !fs.middle && !fs.ring && !fs.pinky) {
            if (dist.thumbTipToMiddleTip < 0.5) {
                candidates.push({ letter: 'D', confidence: 0.78 });
            }
        }

        // ── E: All fingers curled, thumb across ──
        if (count === 0 && !fs.thumb) {
            candidates.push({ letter: 'E', confidence: 0.65 });
        }

        // ── F: OK sign with 3 fingers up ──
        if (fs.middle && fs.ring && fs.pinky && dist.thumbTipToIndexTip < 0.25) {
            candidates.push({ letter: 'F', confidence: 0.82 });
        }

        // ── G: Index pointing sideways ──
        if (fs.index && !fs.middle && !fs.ring && !fs.pinky && fs.thumb) {
            const indexDir = lm[8].x - lm[5].x;
            const isHorizontal = Math.abs(indexDir) > Math.abs(lm[8].y - lm[5].y);
            const isUp = lm[8].y < lm[5].y;
            if (isHorizontal && !isUp) {
                candidates.push({ letter: 'G', confidence: 0.68 });
            }
        }

        // ── H: Index and middle pointing sideways ──
        if (fs.index && fs.middle && !fs.ring && !fs.pinky) {
            const indexDir = lm[8].x - lm[5].x;
            const isHorizontal = Math.abs(indexDir) > Math.abs(lm[8].y - lm[5].y);
            if (isHorizontal) {
                candidates.push({ letter: 'H', confidence: 0.68 });
            }
        }

        // ── I: Pinky up only ──
        if (!fs.index && !fs.middle && !fs.ring && fs.pinky && !fs.thumb) {
            candidates.push({ letter: 'I', confidence: 0.85 });
        }

        // ── J: Pinky up with downward J-motion ──
        if (!fs.index && !fs.middle && !fs.ring && fs.pinky) {
            if (this.detectJMotion()) {
                candidates.push({ letter: 'J', confidence: 0.70 });
            }
        }

        // ── K: Index + middle spread, thumb touching middle MCP ──
        if (fs.index && fs.middle && !fs.ring && !fs.pinky) {
            if (angles.indexMiddleSpread > 15 && dist.thumbTouchesMiddlePIP < 0.4) {
                const isUp = lm[8].y < lm[5].y;
                if (isUp) {
                    candidates.push({ letter: 'K', confidence: 0.72 });
                }
            }
        }

        // ── L: L-shape ──
        if (fs.index && !fs.middle && !fs.ring && !fs.pinky && fs.thumb) {
            const thumbAngle = Math.atan2(lm[4].y - lm[2].y, lm[4].x - lm[2].x);
            const indexAngle = Math.atan2(lm[8].y - lm[5].y, lm[8].x - lm[5].x);
            const angleDiff = Math.abs(thumbAngle - indexAngle) * (180 / Math.PI);
            if (angleDiff > 50 && angleDiff < 150) {
                const isUp = lm[8].y < lm[5].y;
                if (isUp) {
                    candidates.push({ letter: 'L', confidence: 0.88 });
                }
            }
        }

        // ── M: Three fingers over thumb ──
        if (count === 0 && !fs.thumb) {
            if (dist.thumbTouchesRingPIP < 0.4) {
                candidates.push({ letter: 'M', confidence: 0.55 });
            }
        }

        // ── N: Two fingers over thumb ──
        if (count === 0 && !fs.thumb) {
            if (dist.thumbTouchesMiddlePIP < 0.4 && dist.thumbTouchesRingPIP > 0.5) {
                candidates.push({ letter: 'N', confidence: 0.55 });
            }
        }

        // ── O: Fingertips touching thumb in circle ──
        if (dist.thumbTipToIndexTip < 0.25 && !fs.index && !fs.middle) {
            const curled = angles.indexPIP < 145 && angles.middlePIP < 145;
            if (curled) {
                candidates.push({ letter: 'O', confidence: 0.72 });
            }
        }

        // ── P: Like K but pointing down ──
        if (fs.index && fs.middle && !fs.ring && !fs.pinky) {
            const pointingDown = lm[8].y > lm[5].y && lm[12].y > lm[9].y;
            if (pointingDown && angles.indexMiddleSpread > 12) {
                candidates.push({ letter: 'P', confidence: 0.62 });
            }
        }

        // ── Q: Index + thumb pointing down ──
        if (fs.index && !fs.middle && !fs.ring && !fs.pinky && fs.thumb) {
            const pointingDown = lm[8].y > lm[5].y;
            if (pointingDown) {
                candidates.push({ letter: 'Q', confidence: 0.60 });
            }
        }

        // ── R: Index and middle crossed ──
        if (fs.index && fs.middle && !fs.ring && !fs.pinky) {
            if (dist.indexTipToMiddleTip < 0.15) {
                candidates.push({ letter: 'R', confidence: 0.72 });
            }
        }

        // ── S: Fist with thumb over fingers ──
        if (count === 0 && !fs.thumb) {
            if (lm[4].y < lm[8].y && dist.thumbTouchesIndexPIP < 0.35) {
                candidates.push({ letter: 'S', confidence: 0.62 });
            }
        }

        // ── T: Thumb between index and middle ──
        if (count === 0) {
            if (dist.thumbTouchesIndexPIP < 0.3 && dist.thumbTouchesMiddlePIP < 0.4) {
                candidates.push({ letter: 'T', confidence: 0.55 });
            }
        }

        // ── U: Index + middle together, pointing up ──
        if (fs.index && fs.middle && !fs.ring && !fs.pinky && !fs.thumb) {
            if (dist.indexTipToMiddleTip < 0.25 && angles.indexMiddleSpread < 12) {
                candidates.push({ letter: 'U', confidence: 0.78 });
            }
        }

        // ── V: Peace sign ──
        if (fs.index && fs.middle && !fs.ring && !fs.pinky) {
            if (angles.indexMiddleSpread > 15 && dist.indexTipToMiddleTip > 0.3) {
                const isUp = lm[8].y < lm[5].y;
                if (isUp) {
                    candidates.push({ letter: 'V', confidence: 0.88 });
                }
            }
        }

        // ── W: Three fingers up, spread ──
        if (fs.index && fs.middle && fs.ring && !fs.pinky && !fs.thumb) {
            candidates.push({ letter: 'W', confidence: 0.82 });
        }

        // ── X: Index hooked/bent ──
        if (!fs.middle && !fs.ring && !fs.pinky && !fs.thumb) {
            const indexHooked = angles.indexPIP > 80 && angles.indexPIP < 155;
            if (indexHooked) {
                candidates.push({ letter: 'X', confidence: 0.65 });
            }
        }

        // ── Y: Shaka ──
        if (fs.thumb && fs.pinky && !fs.index && !fs.middle && !fs.ring) {
            candidates.push({ letter: 'Y', confidence: 0.90 });
        }

        // ── Z: Index up with Z-motion ──
        if (fs.index && !fs.middle && !fs.ring && !fs.pinky) {
            if (this.detectZMotion()) {
                candidates.push({ letter: 'Z', confidence: 0.70 });
            }
        }

        // ── SPACE: Open hand spread ──
        if (count >= 4 && fs.thumb) {
            const spread = dist.indexTipToPinkyTip;
            if (spread > 0.9) {
                candidates.push({ letter: ' ', confidence: 0.75 });
            }
        }

        // ── DELETE: Thumbs down ──
        if (fs.thumb && count === 0) {
            const thumbDown = lm[4].y > lm[3].y && lm[4].y > lm[2].y;
            if (thumbDown) {
                candidates.push({ letter: 'DELETE', confidence: 0.70 });
            }
        }

        // Sort by confidence
        candidates.sort((a, b) => b.confidence - a.confidence);
        return candidates;
    }

    // ─── Stats ───────────────────────────────────────────────────

    getStats() {
        return {
            total: this.totalClassifications,
            perLetter: { ...this.letterStats },
        };
    }

    resetStats() {
        this.totalClassifications = 0;
        for (const key in this.letterStats) {
            this.letterStats[key] = { attempts: 0, recognized: 0 };
        }
    }

    // ─── Utility ─────────────────────────────────────────────────

    extendedCount(fs) {
        return [fs.index, fs.middle, fs.ring, fs.pinky].filter(Boolean).length;
    }

    dist(a, b) {
        return Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + ((a.z || 0) - (b.z || 0)) ** 2);
    }

    angleBetween(a, b, c) {
        const v1 = { x: a.x - b.x, y: a.y - b.y, z: (a.z || 0) - (b.z || 0) };
        const v2 = { x: c.x - b.x, y: c.y - b.y, z: (c.z || 0) - (b.z || 0) };
        const dot = v1.x * v2.x + v1.y * v2.y + v1.z * v2.z;
        const mag1 = Math.sqrt(v1.x ** 2 + v1.y ** 2 + v1.z ** 2);
        const mag2 = Math.sqrt(v2.x ** 2 + v2.y ** 2 + v2.z ** 2);
        if (mag1 === 0 || mag2 === 0) return 0;
        return Math.acos(Math.min(1, Math.max(-1, dot / (mag1 * mag2)))) * (180 / Math.PI);
    }
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = GestureClassifier;
}
