import com.github.gumtreediff.gen.jdt.JdtTreeGenerator;
import com.github.gumtreediff.matchers.MappingStore;
import com.github.gumtreediff.matchers.heuristic.gt.GreedyBottomUpMatcher;
import com.github.gumtreediff.matchers.heuristic.gt.GreedySubtreeMatcher;
import com.github.gumtreediff.tree.DefaultTree;
import com.github.gumtreediff.tree.Tree;
import com.github.gumtreediff.tree.TypeSet;
import org.eclipse.jdt.core.JavaCore;
import org.eclipse.jdt.core.compiler.IProblem;
import org.eclipse.jdt.core.dom.AST;
import org.eclipse.jdt.core.dom.ASTNode;
import org.eclipse.jdt.core.dom.ASTParser;
import org.eclipse.jdt.core.dom.CompilationUnit;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.lang.reflect.Array;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.regex.Pattern;
import java.util.stream.IntStream;

/**
 * JITGNN's graphs of Java files: the changed part of the syntax tree before and after a commit. One process does many
 * files. The authors start GumTree's `dotdiff` once per file instead, which costs half a second each time, and read
 * its text output. check.py compares the two.
 *
 * java -cp gumtree.jar AstDiff.java [threads]
 *
 * A request on standard input:  int id, byte task, then the file before and after, each as int length + UTF-8 text.
 * An answer on standard output: int id, byte status (0 good, 1 syntax error, 2 GumTree failed, 3 not enough memory).
 *                               When good, both sides:
 *                               int n, int[n] parent, int[n] start, int[n] end, byte[n] changed, int length + the
 *                               labels as UTF-8, one per line. For task 1 instead the number of syntax errors before
 *                               and after, two ints.
 * Answers come in any order, so read the id.
 *
 * A node is changed when it has no partner in the other version (dotdiff paints it red). Kept are the changed nodes,
 * their children, their parents and their parents' other children. parent counts within the kept nodes and is -1 when
 * the authors keep no link to it.
 *
 * Status 1 is rare. Eclipse's parser, which GumTree uses, leaves a method with a syntax error out of the tree and goes
 * on, so a broken file usually gives a smaller graph. Task 1 tells.
 */
public class AstDiff {
    /** Where Python's splitlines, and so the authors' reader, breaks a line. */
    static final Pattern LINE_BREAK = Pattern.compile("[\n\r\u000b\f\u001c-\u001e\u0085\u2028\u2029]");
    static final Pattern POSITION = Pattern.compile("\\[[0-9]+");
    /** The types of node that GumTree's JdtVisitor adds to those of the Eclipse parser. */
    static final String[] MORE_TYPES = {"ASSIGNMENT_OPERATOR", "INFIX_EXPRESSION_OPERATOR",
        "METHOD_INVOCATION_ARGUMENTS", "METHOD_INVOCATION_RECEIVER", "POSTFIX_EXPRESSION_OPERATOR",
        "PREFIX_EXPRESSION_OPERATOR", "TYPE_DECLARATION_KIND", "VARARGS_TYPE"};

    public static void main(String[] args) throws Exception {
        int threads = args.length > 0 ? Integer.parseInt(args[0]) : 1;
        makeTypes();
        DataInputStream in = new DataInputStream(new BufferedInputStream(System.in, 1 << 16));
        DataOutputStream out = new DataOutputStream(new BufferedOutputStream(System.out, 1 << 16));
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        Semaphore places = new Semaphore(threads * 2);      // a long queue of files would fill the memory
        while (true) {
            int id;
            try {
                id = in.readInt();
            } catch (EOFException end) {
                break;
            }
            byte task = in.readByte();
            String before = text(in), after = text(in);
            places.acquire();
            pool.execute(() -> {
                try {
                    byte[] answer = answer(id, task, before, after);
                    synchronized (out) {
                        out.write(answer);
                        out.flush();
                    }
                } catch (IOException gone) {
                    System.exit(1);                         // nobody reads the answers any more
                } finally {
                    places.release();
                }
            });
        }
        pool.shutdown();
        pool.awaitTermination(365, TimeUnit.DAYS);
    }

    /**
     * GumTree makes one object for every type of node when it first meets the type, and compares the types of two nodes
     * by these objects. Its table of them is not made for threads: two that meet a type at the same moment make two
     * objects, and then the same code before and after looks changed. So make all of them before the threads start.
     */
    static void makeTypes() {
        for (int kind = 1; kind < 256; kind++) {
            try {
                TypeSet.type(ASTNode.nodeClassForType(kind).getSimpleName());
            } catch (IllegalArgumentException nothing) {
                // no type of node has this number
            }
        }
        for (String name : MORE_TYPES)
            TypeSet.type(name);
    }

    static String text(DataInputStream in) throws IOException {
        byte[] bytes = new byte[in.readInt()];
        in.readFully(bytes);
        return new String(bytes, StandardCharsets.UTF_8);
    }

    static byte[] answer(int id, byte task, String before, String after) throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        DataOutputStream out = new DataOutputStream(bytes);
        out.writeInt(id);
        try {
            if (task == 1) {
                int a = syntaxErrors(before), b = syntaxErrors(after);
                out.writeByte(0);
                out.writeInt(a);
                out.writeInt(b);
                return bytes.toByteArray();
            }
            Tree src = numbered(new JdtTreeGenerator().generateFrom().string(before).getRoot(), 1);
            Tree dst = numbered(new JdtTreeGenerator().generateFrom().string(after).getRoot(), -1);
            MappingStore pairs = pairs(src, dst, ASKED.again(before));
            out.writeByte(0);
            write(src, pairs, out);
            write(dst, pairs, out);
        } catch (Exception | StackOverflowError | OutOfMemoryError e) {
            int status = e.getClass().getSimpleName().equals("SyntaxException") ? 1 : e instanceof OutOfMemoryError ? 3 : 2;
            if (status > 1)
                System.err.println("file " + id + ": " + e);
            bytes.reset();
            out.writeInt(id);
            out.writeByte(status);
        }
        return bytes.toByteArray();
    }

    /**
     * The same tree with numbered nodes. GumTree keeps nodes in hash sets, and when two pairs of nodes are equally
     * good, the one it meets first wins. With Java's own hash codes that is a matter of chance, and about one file in
     * 6,000 gets another graph from time to time. sign: 1 for the file before and -1 for the file after, so that no
     * number comes twice.
     */
    static Tree numbered(Tree root, int sign) {
        IdentityHashMap<Tree, Tree> copies = new IdentityHashMap<>();
        for (Tree node : root.preOrder()) {
            Tree copy = new Node(node, sign * (copies.size() + 1));
            if (node != root)
                copies.get(node.getParent()).addChild(copy);
            copies.put(node, copy);
        }
        return copies.get(root);
    }

    static final class Node extends DefaultTree {
        private final int hash;

        Node(Tree node, int number) {
            super(node.getType(), node.getLabel());
            setPos(node.getPos());
            setLength(node.getLength());
            // Scrambled, because GumTree adds the codes of a pair. With plain numbers many pairs would share a code,
            // and Java orders those by chance again. These are the last steps of MurmurHash3, which keep numbers apart.
            int h = number;
            h = (h ^ h >>> 16) * 0x85ebca6b;
            h = (h ^ h >>> 13) * 0xc2b2ae35;
            hash = h ^ h >>> 16;
        }

        @Override
        public int hashCode() {
            return hash;
        }
    }

    /**
     * The pairs of nodes that GumTree's standard matcher finds. Only the last step is ours, see EditDistance.
     * remember: the file before the commit was asked about already, so more edits of the same file may follow.
     */
    static MappingStore pairs(Tree src, Tree dst, boolean remember) {
        MappingStore same = new GreedySubtreeMatcher().match(src, dst, new MappingStore(src, dst));
        return new GreedyBottomUpMatcher() {
            @Override
            protected void lastChanceMatch(MappingStore pairs, Tree one, Tree other) {
                if (one.getMetrics().size < sizeThreshold || other.getMetrics().size < sizeThreshold)
                    new EditDistance(one, other).addTo(pairs, remember);
            }
        }.match(src, dst, same);
    }

    /** The last files that were asked about, by their hash codes. A wrong answer would only cost time. */
    static final Recent ASKED = new Recent();

    static final class Recent extends LinkedHashMap<Long, Boolean> {
        synchronized boolean again(String text) {
            return put((long) text.length() << 32 | text.hashCode() & 0xffffffffL, true) != null;
        }

        @Override
        protected boolean removeEldestEntry(Map.Entry<Long, Boolean> eldest) {
            return size() > 1000;
        }
    }

    /**
     * The tree edit distance of Zhang and Shasha (1989) between two subtrees, and the pairs of nodes it leaves in place.
     * It gives the same pairs as GumTree's ZsMatcher, with the same costs and the same choice among equals.
     *
     * ZsMatcher takes 97% of the time of a comparison. This one measures how alike two labels are directly and only once,
     * and it can remember what it found. A method that tries thousands of edits of a file changes one small spot each
     * time, and nearly all subtrees stay as they were.
     */
    static final class EditDistance {
        /** What was found for a tree and a subtree of the other one: the pairs of nodes, or the distances between all
         *  their parts that start at the subtree's first leaf. Together they may fill an eighth of the memory, and the
         *  ones that were not used for longest go first. */
        private static final class Known extends LinkedHashMap<Key, Object> {
            private final long most = Runtime.getRuntime().maxMemory() / 64;
            private long size = 0;

            Known() {
                super(1 << 12, 0.75f, true);
            }

            synchronized Object of(Key key) {
                return get(key);
            }

            synchronized void add(Key key, Object found) {
                Object old = put(key, found);
                size += Array.getLength(found) - (old == null ? 0 : Array.getLength(old));
                for (var eldest = values().iterator(); size > most && eldest.hasNext(); eldest.remove())
                    size -= Array.getLength(eldest.next());
            }
        }

        /** Both subtrees by a fingerprint of 128 bits of their types, labels and shape. */
        private record Key(long tree, long tree2, long part, long part2, boolean pairs) { }

        private static final Known KNOWN = new Known();

        /** A subtree's nodes, numbered from 1 with the children before their parent. */
        private static final class Nodes {
            final List<Tree> tree = new ArrayList<>();
            final List<long[]> labels = new ArrayList<>();          // the pieces of each label, once per label
            final int[] label;                                      // the number of a node's label, or -1 without one
            final int[] leaf;                                       // the number of the first leaf below a node
            final int[] roots;                                      // the last node for each first leaf
            final long[][] print;                                   // two fingerprints of the subtree of each node

            Nodes(Tree root) {
                root.postOrder().forEach(tree::add);
                int n = tree.size();
                label = new int[n + 1];
                leaf = new int[n + 1];
                print = new long[2][n + 1];
                int[] last = new int[n + 1];
                Map<String, Integer> numbers = new HashMap<>();
                IdentityHashMap<Tree, Integer> place = new IdentityHashMap<>();
                for (int i = 1; i <= n; i++) {
                    Tree node = tree.get(i - 1);
                    place.put(node, i);
                    leaf[i] = node.isLeaf() ? i : leaf[place.get(node.getChild(0))];
                    last[leaf[i]] = i;
                    for (int k = 0; k < 2; k++) {
                        long mixed = mixed(mixed(k + 1, node.getType().name), node.getLabel());
                        for (Tree child : node.getChildren())
                            mixed = mixed(mixed, print[k][place.get(child)]);
                        print[k][i] = mixed(mixed, node.getChildren().size());
                    }
                    label[i] = node.getLabel().isEmpty() ? -1 : numbers.computeIfAbsent(node.getLabel(), text -> {
                        labels.add(pieces(text));
                        return labels.size() - 1;
                    });
                }
                roots = Arrays.stream(last).filter(i -> i > 0).sorted().toArray();
            }

            /** The nodes that start at the same leaf as node i, up to i itself. */
            int[] path(int i) {
                return IntStream.rangeClosed(leaf[i], i).filter(k -> leaf[k] == leaf[i]).toArray();
            }

            static long mixed(long sofar, String text) {
                for (int i = 0; i < text.length(); i++)
                    sofar = (sofar ^ text.charAt(i)) * 0x100000001b3L;
                return mixed(sofar, text.length());
            }

            /** The last steps of SplitMix64, which spread every bit. */
            static long mixed(long sofar, long next) {
                long h = sofar * 0x9e3779b97f4a7c15L + next;
                h = (h ^ h >>> 30) * 0xbf58476d1ce4e5b9L;
                h = (h ^ h >>> 27) * 0x94d049bb133111ebL;
                return h ^ h >>> 31;
            }
        }

        private final Nodes a, b;
        private final int n, m;                                     // how many nodes they have
        private double[][] trees, forests, renames;

        EditDistance(Tree one, Tree other) {
            a = new Nodes(one);
            b = new Nodes(other);
            n = a.tree.size();
            m = b.tree.size();
        }

        private Key key(int j, boolean pairs) {
            return new Key(a.print[0][n], a.print[1][n], b.print[0][j], b.print[1][j], pairs);
        }

        /** What it costs to turn a node into another one. To add or to delete a node costs 1. */
        private double cost(int i, int j) {
            if (a.tree.get(i - 1).getType() != b.tree.get(j - 1).getType())
                return Double.MAX_VALUE;
            if (a.label[i] < 0 || b.label[j] < 0)
                return 1;
            double[] row = renames[a.label[i]];
            if (row == null) {
                row = renames[a.label[i]] = new double[b.labels.size()];
                Arrays.fill(row, -1);
            }
            if (row[b.label[j]] < 0)
                row[b.label[j]] = 1D - alike(a.labels.get(a.label[i]), b.labels.get(b.label[j]));
            return row[b.label[j]];
        }

        /** All pieces of three characters of a label, sorted. It gets ## at both ends first. */
        static long[] pieces(String label) {
            String text = "##" + label + "##";
            long[] found = new long[text.length() - 2];
            for (int i = 0; i < found.length; i++)
                found[i] = (long) text.charAt(i) << 32 | (long) text.charAt(i + 1) << 16 | text.charAt(i + 2);
            Arrays.sort(found);
            return found;
        }

        /** The share of their pieces that two labels have in common: the qGramsDistance of GumTree's SimMetrics. */
        static float alike(long[] one, long[] other) {
            int i = 0, j = 0, common = 0;
            while (i < one.length && j < other.length) {
                long difference = one[i] - other[j];
                common += difference == 0 ? 1 : 0;
                i += difference <= 0 ? 1 : 0;
                j += difference >= 0 ? 1 : 0;
            }
            int all = one.length + other.length;
            return 1f - (float) (all - 2 * common) / all;
        }

        /** The distances between the parts of two trees, up to the trees i and j themselves. Nearly all time goes here. */
        private void compare(int i, int j) {
            int top = a.leaf[i], left = b.leaf[j];
            int[] leaf = b.leaf;
            double[] above = forests[top - 1];
            above[left - 1] = 0;
            for (int y = left; y <= j; y++)
                above[y] = above[y - 1] + 1;
            for (int x = top; x <= i; x++) {
                double[] row = forests[x], tree = trees[x], before = forests[a.leaf[x] - 1];
                above = forests[x - 1];
                double last = row[left - 1] = above[left - 1] + 1;
                boolean whole = a.leaf[x] == top;
                for (int y = left; y <= j; y++) {
                    double least = above[y] < last ? above[y] + 1 : last + 1, kept;
                    if (whole && leaf[y] == left) {
                        kept = above[y - 1] + cost(x, y);
                        tree[y] = kept < least ? kept : least;
                    } else {
                        kept = before[leaf[y] - 1] + tree[y];
                    }
                    row[y] = last = kept < least ? kept : least;
                }
            }
        }

        /** Fills in the distances between all subtrees. Those to a subtree j need only j itself and the whole tree a. */
        private void compareAll(boolean remember) {
            trees = new double[n + 1][m + 1];
            forests = new double[n + 1][m + 1];
            renames = new double[a.labels.size()][];
            for (int j : b.roots) {
                int[] path = remember ? b.path(j) : null;
                double[] known = remember ? (double[]) KNOWN.of(key(j, false)) : null;
                if (known != null) {
                    for (int x = 1, k = 0; x <= n; x++)
                        for (int y : path)
                            trees[x][y] = known[k++];
                    continue;
                }
                for (int i : a.roots)
                    compare(i, j);
                if (remember) {
                    known = new double[n * path.length];
                    for (int x = 1, k = 0; x <= n; x++)
                        for (int y : path)
                            known[k++] = trees[x][y];
                    KNOWN.add(key(j, false), known);
                }
            }
        }

        /** The partner of each node of a in b, or 0. Walks back through the distances, as ZsMatcher does. */
        private int[] partners() {
            int[] partner = new int[n + 1];
            ArrayDeque<int[]> open = new ArrayDeque<>();
            open.push(new int[] {n, m});
            while (!open.isEmpty()) {
                int[] ends = open.pop();
                compare(ends[0], ends[1]);
                int x = ends[0], y = ends[1], top = a.leaf[x] - 1, left = b.leaf[y] - 1;
                while (x > top || y > left) {
                    if (x > top && forests[x - 1][y] + 1 == forests[x][y]) {
                        x--;
                    } else if (y > left && forests[x][y - 1] + 1 == forests[x][y]) {
                        y--;
                    } else if (a.leaf[x] - 1 == top && b.leaf[y] - 1 == left) {
                        if (a.tree.get(x - 1).getType() != b.tree.get(y - 1).getType())
                            throw new IllegalStateException("two types of node cannot be a pair");
                        partner[x--] = y--;
                    } else {
                        open.push(new int[] {x, y});
                        x = a.leaf[x] - 1;
                        y = b.leaf[y] - 1;
                    }
                }
            }
            return partner;
        }

        /** Adds the pairs of nodes that have no partner yet. */
        void addTo(MappingStore pairs, boolean remember) {
            int[] partner = remember ? (int[]) KNOWN.of(key(m, true)) : null;
            if (partner == null) {
                compareAll(remember);
                partner = partners();
                if (remember)
                    KNOWN.add(key(m, true), partner);
            }
            for (int x = 1; x <= n; x++)
                if (partner[x] > 0 && pairs.isMappingAllowed(a.tree.get(x - 1), b.tree.get(partner[x] - 1)))
                    pairs.addMapping(a.tree.get(x - 1), b.tree.get(partner[x] - 1));
        }
    }

    /** With the parser settings of GumTree's AbstractJdtTreeGenerator. */
    static int syntaxErrors(String text) {
        ASTParser parser = ASTParser.newParser(AST.JLS14);
        Map<String, String> options = JavaCore.getOptions();
        JavaCore.setComplianceOptions(JavaCore.VERSION_14, options);
        parser.setCompilerOptions(options);
        parser.setSource(text.toCharArray());
        int n = 0;
        for (IProblem problem : ((CompilationUnit) parser.createAST(null)).getProblems())
            n += problem.isError() ? 1 : 0;
        return n;
    }

    /** One version of the file. */
    static void write(Tree root, MappingStore pairs, DataOutputStream out) throws IOException {
        List<Tree> nodes = new ArrayList<>();
        IdentityHashMap<Tree, Integer> place = new IdentityHashMap<>();
        for (Tree node : root.preOrder()) {
            place.put(node, nodes.size());
            nodes.add(node);
        }
        int n = nodes.size();
        boolean[] changed = new boolean[n], centre = new boolean[n];    // a centre keeps its children and their links
        int[] parent = new int[n];
        for (int i = 0; i < n; i++) {
            Tree node = nodes.get(i);
            parent[i] = node == root ? -1 : place.get(node.getParent());
            changed[i] = !pairs.isSrcMapped(node) && !pairs.isDstMapped(node) && readable(dotLabel(node));
            if (changed[i]) {
                centre[i] = true;
                if (parent[i] >= 0)
                    centre[parent[i]] = true;
            }
        }
        int[] kept = new int[n], now = new int[n];
        int k = 0;
        for (int i = 0; i < n; i++) {
            now[i] = -1;
            if (centre[i] || parent[i] >= 0 && centre[parent[i]]) {
                now[i] = k;
                kept[k++] = i;
            }
        }
        out.writeInt(k);
        for (int j = 0; j < k; j++) {
            int p = parent[kept[j]];
            out.writeInt(p >= 0 && centre[p] ? now[p] : -1);
        }
        for (int j = 0; j < k; j++)
            out.writeInt(nodes.get(kept[j]).getPos());
        for (int j = 0; j < k; j++)
            out.writeInt(nodes.get(kept[j]).getEndPos());
        for (int j = 0; j < k; j++)
            out.writeByte(changed[kept[j]] ? 1 : 0);
        StringBuilder labels = new StringBuilder();
        for (int j = 0; j < k; j++) {
            String label = dotLabel(nodes.get(kept[j]));
            labels.append(j > 0 ? "\n" : "").append(readable(label) ? POSITION.split(label, 2)[0].strip() : "unknown");
        }
        byte[] text = labels.toString().getBytes(StandardCharsets.UTF_8);
        out.writeInt(text.length);
        out.write(text);
    }

    /** The label as dotdiff writes it: with quotes, blanks go too, and everything is cut at 30 characters. */
    static String dotLabel(Tree node) {
        String label = node.toString();
        if (label.contains("\"") || label.contains("\\s"))
            label = label.replaceAll("\"", "").replaceAll("\\s", "").replaceAll("\\\\", "");
        return label.length() > 30 ? label.substring(0, 30) : label;
    }

    /** The authors read dotdiff's text line by line, and lose a node whose label breaks the line. */
    static boolean readable(String label) {
        return !LINE_BREAK.matcher(label).find();
    }
}
