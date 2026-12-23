// Joern export for the code-lines builder (Phase 6 of the model study). Run by joern.py as
//     joern --script export.sc --param cpgFile=<cpg.bin> --param changedFile=<changed.tsv> --param outFile=<out.tsv>
// changed.tsv has one line per file: <path as Joern names it>\t<changed head line>,<changed head line>,...
// For every method with a node on a changed line, it writes the method, all its AST nodes, and the CFG, CDG and
// REACHING_DEF edges between them. A node without a line gets -1: Joern makes such nodes when it rewrites code (a
// for-each loop becomes iterator calls), and control flows through them. Expression-level nodes are kept, so the lines can be grouped differently
// later without running Joern again. joern-parse already adds the data-flow layer (REACHING_DEF) in Joern 2.0.329.
//     M <tab> method id <tab> file <tab> full name <tab> first line <tab> last line
//     N <tab> node id <tab> label <tab> line <tab> call name or control structure type
//     E <tab> CFG | CDG | REACHING_DEF <tab> from node id <tab> to node id
import scala.jdk.CollectionConverters._
import io.shiftleft.codepropertygraph.generated.nodes.{Call, ControlStructure}

@main def exec(cpgFile: String, changedFile: String, outFile: String) = {
  // joern-parse has added every layer read here. Loading without enhance skips the passes importCpg would run again,
  // whose type recovery fails on real batches (a NullPointerException in overflowdb, Joern 2.0.329).
  importCpg(cpgFile, enhance = false)
  val changed: Map[String, Set[Int]] = scala.io.Source.fromFile(changedFile, "UTF-8").getLines()
    .filter(_.contains("\t")).map { row =>
      val parts = row.split("\t")
      parts(0) -> parts(1).split(",").filter(_.nonEmpty).map(_.toInt).toSet
    }.toMap
  val kinds = List("CFG", "CDG", "REACHING_DEF")
  val clean = (s: String) => s.replace("\t", " ").replace("\n", " ").replace("\r", " ")
  val out = new java.io.PrintWriter(outFile, "UTF-8")
  cpg.method.isExternal(false).foreach { m =>
    val lines = changed.getOrElse(m.filename, Set.empty[Int])
    val nodes = m.ast.l
    if (lines.nonEmpty && nodes.exists(n => n.lineNumber.exists(l => lines.contains(l.toInt)))) {
      val ids = nodes.map(_.id()).toSet
      out.println(s"M\t${m.id()}\t${m.filename}\t${clean(m.fullName)}\t${m.lineNumber.map(_.toInt).getOrElse(-1)}\t" +
        s"${m.lineNumberEnd.map(_.toInt).getOrElse(-1)}")
      nodes.foreach { n =>
        val detail = n match {
          case c: Call => c.name
          case c: ControlStructure => c.controlStructureType
          case _ => ""
        }
        out.println(s"N\t${n.id()}\t${n.label}\t${n.lineNumber.map(_.toInt).getOrElse(-1)}\t${clean(detail)}")
        for (kind <- kinds; edge <- n.outE(kind).asScala if ids.contains(edge.inNode().id()))
          out.println(s"E\t$kind\t${n.id()}\t${edge.inNode().id()}")
      }
    }
  }
  out.close()
}
