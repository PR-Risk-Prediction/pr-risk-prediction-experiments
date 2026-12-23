package demo;
import java.util.List;
public class Foo {
    private int total = 0;
    public int sum(List<Integer> xs, int limit) {
        int s = 0;
        for (int x : xs) {
            if (x > limit) {
                // a comment
                continue;
            }
            s += x;
        }
        total = s;
        return compute(s);
    }
    private int compute(int v) {
        try {
            return v * 2;
        } catch (RuntimeException e) {
            throw e;
        }
    }
}
