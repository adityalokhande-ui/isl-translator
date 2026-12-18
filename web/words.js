/**
 * Word Dictionary & Prediction Engine
 * Trie-based prefix matching for fast word suggestions
 */

class WordPredictor {
    constructor() {
        this.trie = {};
        this.maxSuggestions = 5;
        this.buildTrie();
    }

    buildTrie() {
        const words = COMMON_WORDS;
        for (const word of words) {
            let node = this.trie;
            for (const ch of word.toUpperCase()) {
                if (!node[ch]) node[ch] = {};
                node = node[ch];
            }
            node._end = true;
            node._word = word.toUpperCase();
        }
    }

    predict(prefix) {
        if (!prefix || prefix.length < 1) return [];
        prefix = prefix.toUpperCase();

        // Navigate to prefix node
        let node = this.trie;
        for (const ch of prefix) {
            if (!node[ch]) return [];
            node = node[ch];
        }

        // BFS to find words
        const results = [];
        const queue = [node];
        while (queue.length > 0 && results.length < this.maxSuggestions) {
            const current = queue.shift();
            if (current._end) results.push(current._word);
            for (const key in current) {
                if (key !== '_end' && key !== '_word') {
                    queue.push(current[key]);
                }
            }
        }
        return results;
    }
}

// Top 1500 English words sorted by frequency
const COMMON_WORDS = [
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on", "with",
    "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
    "or", "an", "will", "my", "one", "all", "would", "there", "their", "what", "so", "up", "out", "if",
    "about", "who", "get", "which", "go", "me", "when", "make", "can", "like", "time", "no", "just",
    "him", "know", "take", "people", "into", "year", "your", "good", "some", "could", "them", "see",
    "other", "than", "then", "now", "look", "only", "come", "its", "over", "think", "also", "back",
    "after", "use", "two", "how", "our", "work", "first", "well", "way", "even", "new", "want",
    "because", "any", "these", "give", "day", "most", "us", "great", "between", "need", "large",
    "hand", "high", "year", "keep", "place", "help", "every", "never", "start", "city", "earth",
    "eye", "light", "thought", "head", "under", "story", "saw", "far", "sea", "draw", "left",
    "late", "run", "while", "press", "close", "night", "real", "life", "few", "north", "open",
    "seem", "together", "next", "white", "children", "begin", "got", "walk", "example", "ease",
    "paper", "group", "always", "music", "those", "both", "mark", "often", "letter", "until",
    "mile", "river", "car", "feet", "care", "second", "book", "carry", "took", "science", "eat",
    "room", "friend", "began", "idea", "fish", "mountain", "stop", "once", "base", "hear", "horse",
    "cut", "sure", "watch", "color", "face", "wood", "main", "enough", "plain", "girl", "usual",
    "young", "ready", "above", "ever", "red", "list", "though", "feel", "talk", "bird", "soon",
    "body", "dog", "family", "direct", "pose", "leave", "song", "measure", "door", "product",
    "black", "short", "numeral", "class", "wind", "question", "happen", "complete", "ship", "area",
    "half", "rock", "order", "fire", "south", "problem", "piece", "told", "knew", "pass", "since",
    "top", "whole", "king", "space", "heard", "best", "hour", "better", "true", "during", "hundred",
    "five", "remember", "step", "early", "hold", "west", "ground", "interest", "reach", "fast",
    "verb", "sing", "listen", "six", "table", "travel", "less", "morning", "ten", "simple",
    "several", "vowel", "toward", "war", "lay", "against", "pattern", "slow", "center", "love",
    "person", "money", "serve", "appear", "road", "map", "rain", "rule", "govern", "pull", "cold",
    "notice", "voice", "unit", "power", "town", "fine", "certain", "fly", "fall", "lead", "cry",
    "dark", "machine", "note", "wait", "plan", "figure", "star", "box", "noun", "field", "rest",
    "correct", "able", "pound", "done", "beauty", "drive", "stood", "contain", "front", "teach",
    "week", "final", "gave", "green", "oh", "quick", "develop", "ocean", "warm", "free", "minute",
    "strong", "special", "mind", "behind", "clear", "tail", "produce", "fact", "street", "inch",
    "multiply", "nothing", "course", "stay", "wheel", "full", "force", "blue", "object", "decide",
    "surface", "deep", "moon", "island", "foot", "system", "busy", "test", "record", "boat",
    "common", "gold", "possible", "plane", "stead", "dry", "wonder", "laugh", "thousand", "ago",
    "ran", "check", "game", "shape", "equate", "hot", "miss", "brought", "heat", "snow", "tire",
    "bring", "yes", "distant", "fill", "east", "paint", "language", "among", "grand", "ball",
    "yet", "wave", "drop", "heart", "am", "present", "heavy", "dance", "engine", "position",
    "arm", "wide", "sail", "material", "size", "vary", "settle", "speak", "weight", "general",
    "ice", "matter", "circle", "pair", "include", "divide", "syllable", "felt", "perhaps",
    "pick", "sudden", "count", "reason", "square", "exact", "bone", "age", "skill", "trade",
    "deal", "experiment", "bottom", "key", "iron", "single", "stick", "flat", "twenty", "skin",
    "smile", "crease", "hole", "jump", "baby", "eight", "village", "meet", "root", "buy", "raise",
    "solve", "metal", "whether", "push", "seven", "paragraph", "third", "shall", "held", "hair",
    "describe", "cook", "floor", "either", "result", "burn", "hill", "safe", "cat", "century",
    "consider", "type", "law", "bit", "coast", "copy", "phrase", "silent", "tall", "sand",
    "soil", "roll", "temperature", "finger", "industry", "value", "fight", "lie", "beat",
    "excite", "natural", "view", "sense", "ear", "else", "quite", "broke", "case", "middle",
    "kill", "son", "lake", "moment", "scale", "loud", "spring", "observe", "child", "straight",
    "consonant", "nation", "dictionary", "milk", "speed", "method", "organ", "pay", "age",
    "section", "dress", "cloud", "surprise", "quiet", "stone", "tiny", "climb", "cool", "design",
    "poor", "lot", "indicate", "violence", "substance", "gather", "shop", "stretch", "throw",
    "shine", "property", "column", "molecule", "select", "wrong", "gray", "repeat", "require",
    "broad", "prepare", "salt", "nose", "plural", "anger", "claim", "continent", "happen", "element",
    "thank", "hello", "world", "please", "sorry", "yes", "no", "good", "bad", "happy", "sad",
    "love", "hate", "friend", "enemy", "water", "food", "home", "school", "work", "play",
    "read", "write", "learn", "teach", "study", "sign", "language", "hand", "finger", "gesture",
    "speak", "talk", "listen", "hear", "see", "look", "watch", "feel", "touch", "move",
    "right", "wrong", "correct", "accurate", "true", "false", "maybe", "perhaps", "always",
    "never", "sometimes", "often", "rarely", "today", "tomorrow", "yesterday", "morning",
    "afternoon", "evening", "night", "day", "week", "month", "year", "time", "clock", "hour",
    "minute", "second", "fast", "slow", "quick", "stop", "start", "begin", "end", "finish",
    "open", "close", "big", "small", "large", "little", "tall", "short", "long", "wide",
    "narrow", "thick", "thin", "heavy", "light", "hard", "soft", "hot", "cold", "warm", "cool",
    "wet", "dry", "clean", "dirty", "new", "old", "young", "beautiful", "ugly", "pretty",
    "nice", "mean", "kind", "cruel", "smart", "clever", "stupid", "brave", "scared", "afraid",
    "angry", "calm", "excited", "bored", "tired", "awake", "asleep", "alive", "dead", "sick",
    "healthy", "strong", "weak", "rich", "poor", "hungry", "thirsty", "full", "empty", "busy",
    "free", "safe", "dangerous", "easy", "difficult", "important", "simple", "complex",
    "possible", "impossible", "real", "fake", "public", "private", "common", "rare",
    "normal", "strange", "natural", "artificial", "modern", "ancient", "local", "global",
    "national", "international", "human", "animal", "plant", "nature", "earth", "sky",
    "sun", "moon", "star", "cloud", "rain", "snow", "wind", "storm", "fire", "water",
    "ocean", "river", "lake", "mountain", "hill", "valley", "forest", "desert", "island",
    "beach", "city", "town", "village", "country", "state", "road", "street", "bridge",
    "building", "house", "apartment", "room", "door", "window", "wall", "floor", "ceiling",
    "table", "chair", "bed", "desk", "computer", "phone", "screen", "camera", "picture",
    "photo", "video", "music", "song", "dance", "art", "book", "paper", "pen", "pencil",
    "color", "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black",
    "white", "gray", "silver", "gold", "number", "zero", "three", "four", "five", "six",
    "seven", "eight", "nine", "hundred", "thousand", "million", "billion"
];

if (typeof module !== 'undefined' && module.exports) {
    module.exports = { WordPredictor, COMMON_WORDS };
}
