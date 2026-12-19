import 'package:flutter_test/flutter_test.dart';
import 'package:pose_test_demo/main.dart';

void main() {
  testWidgets('stretch app starts', (WidgetTester tester) async {
    await tester.pumpWidget(const StretchApp());
    expect(find.textContaining('Stretch'), findsOneWidget);
  });
}
