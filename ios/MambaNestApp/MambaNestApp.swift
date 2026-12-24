import SwiftUI

@main
struct MambaNestApp: App {
    @StateObject private var viewModel = ChatViewModel()

    var body: some Scene {
        WindowGroup {
            ChatRootView(vm: viewModel)
        }
    }
}
