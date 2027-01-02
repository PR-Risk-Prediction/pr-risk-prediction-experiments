import com.github.gumtreediff.gen.jdt.JdtTreeGenerator;
import com.github.gumtreediff.matchers.MappingStore;
import com.github.gumtreediff.matchers.Matchers;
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
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.regex.Pattern;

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
            MappingStore pairs = Matchers.getInstance().getMatcher().match(src, dst);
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
